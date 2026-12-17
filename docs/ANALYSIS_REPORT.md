# Review saved Spearman and LMM analyses

Spearman tables include `r_squared`, defined as the saved Spearman `rho`
multiplied by itself. It appears in the main HTML table, ROI details, and CSV
exports that can be opened in Excel. The generator derives it from `rho` in
memory for older results as well; unavailable correlations stay unavailable.
Matrix colors continue to show signed `rho`. Squared Spearman correlation is
a rank-based summary and is not the regression model's coefficient of determination.

Saved results expose the effective global-field normalization as
`normed_global_field` in the HTML result tables, run inventory, ROI details,
CSV exports, and PDF inventory/context. `True` means the ROI predictor was
divided by the same observation's whole-brain mean; stimulation scaling remains
a separate operation. Original ROI names are retained. The saved
`normalization_method` and `normalization_column` identify the operation and
divisor, including when normalization was already present in the input master.
For a run containing several normalization states, provenance leaves its scalar
flag blank and lists each state in `normalization_descriptors`.

Raw and normalized analyses from the same master can appear together. Expanded
`analyses.tsv` registries take precedence over source-only `masters.tsv` for
both Spearman and regression. Analysis names must remain distinct. Regression
matrices, forest axes, stability summaries, and PDF facets separate normalization
variants. Source hashes describe the supplied master; a matching hash alone
does not establish that two analyses used the same field transformation.

For older results, the reporter derives the flag from explicit `none`
normalization or `divide` by `<field_name>_brain_mean`. Other known divisors
produce `False`; ambiguous missing metadata remains unknown (blank in CSVs).
Conflicting saved flags and normalization descriptors are rejected. Reporting
does not normalize values or modify saved analysis outputs. Optional FDR
correction retains its existing families across all included variants.

Multi-formula regression batches include `formula_name` in their result
registry. The report shows that label in regression tables, inventory, matrix
headings, forest labels, and exports, and retains the actual saved full/null
formulas. Stability summaries and PDF facets separate distinct formula pairs.
The existing report command and optional FDR scope are unchanged.

Gaussian identity and log-link runs use the same report command. For new
multi-link batches, discovery reads `analyses.tsv` before the legacy
`masters.tsv`. Existing results missing link metadata are interpreted as
Gaussian/identity for known OLS/MixedLM backends, in memory only.

The regression link selector defaults to all available links and updates the
live inventory, tables, matrices, and filtered CSV exports. It does not filter
Spearman. Coefficient scales remain separate in matrix/forest plots, stability
summaries, and PDF facets: identity uses the CGI-change scale; log uses the
log-mean CGI-change scale. Estimates and intervals are not exponentiated.
Failed inference, provisional AIC, and prediction-bound diagnostics remain
visible. Optional regression FDR adjustment covers included links together
within `(outcome, field_name, term)` families; filtering does not recalculate it.

The unavailable-coefficient-inference note now separates fits that converged,
did not converge, or have unknown convergence, and lists their saved failure
reasons. The same counts follow browser filters in the run inventory and its
CSV export. Convergence, a verified likelihood, and coefficient inference are
separate outcomes: a verified random-variance boundary may retain provisional
AIC while its Wald inference stays unavailable. ROI details show saved
convergence/boundary diagnostics and optional backend-version-2 optimizer and
polishing diagnostics. No coefficient inference is manufactured from a failed
fit. Both historical metadata and sex-specific formula pairs remain readable.

`cli/postprocessing/report.py` builds a self-contained HTML report and
consolidated CSVs from existing analysis outputs. It reads final aggregate
tables and saved manifests. It does not fit models, run correlations, load
clinical masters, or change computation scripts.

## Generate a report

Use Python 3.10 or newer, then supply either or both analysis run directories.
The reporting script uses only the Python standard library:

```bash
python3 /projects/p32903/Alex2/ect-workflow/cli/postprocessing/report.py \
  --spearman-run /projects/p32903/Alex2/results/analysis/spearman_cgi_change_qoi/spearman_20261208_140516_5580307 \
  --lmm-run /projects/p32903/Alex2/results/analysis/lmm_cgi_change_qoi/lmm_20261208_145425_5586176 \
  --output-dir /projects/p32903/Alex2/results/analysis/reports/cgi_change_review
```

Open the resulting `index.html` in a browser. The report works offline and
requires no server or downloaded JavaScript libraries. The command can run
from any working directory.

The output directory must be new. An existing directory is rejected rather
than overwritten. If `--output-dir` is omitted for a timestamped batch run,
the command selects a fresh `reports/report_<timestamp>/` directory under
the shared analysis root. For a standalone analysis directory, it places
`reports/report_<timestamp>/` under that directory's parent. The command
prints the selected location. Timestamps use `America/Chicago`.

| Option | Meaning |
| --- | --- |
| `--spearman-run` | Batch root containing per-master Spearman results, or one analysis directory; repeat to combine runs |
| `--lmm-run` | Batch root containing `lmm/<analysis>/`, or one analysis directory; repeat to combine runs |
| `--output-dir` | New destination directory; optional |
| `--alpha` | Significance cutoff, default `0.05` |
| `--fdr-method` | `none` by default; optionally `bh` or `by` |
| `--title` | Report title, default `Analysis review` |
| `--pdf` | Also write a static `report.pdf`; requires Matplotlib |
| `--pdf-terms` | Regression terms in the PDF, default `E E:ef_sf` |

At least one input run is required. Supplying only one analysis type produces
a report for that type.

## Run the analyses and reports together

From the repository root, preview the full batch or submit it to Slurm.

```bash
bash runners/analysis/full/main.sh --dry-run
bash runners/analysis/full/main.sh
```

The launcher uses the existing HCP parcel, HCP cortex, Yeo2011, and rebuilt
CAB-NP masters for mean, 5% trimmed mean, and 95th percentile ROI fields.
It fits regressions with sex as a fixed effect and uses identity and log
links for both raw and globally normalized fields. Spearman uses both saved
predictor families (unscaled and stimulation-scaled) for each field
representation. The binned-age sensitivity analysis refits all four atlases.
CAB-NP uses per-feature missing-data handling in both age analyses. The
launcher reads its binned-age registry from
`cabnp_global_field_20261216_bin_age/clinical/masters.tsv` under the CAB-NP
master directory, or from `BINNED_CABNP_MASTERS_TSV` when set. Spearman ranks
are identical for the standard and binned-age inputs.

Each submission prints a fresh directory under `results/analysis/full/` and
records the Slurm IDs in `jobs.tsv`. After their analysis jobs succeed,
`report_standard/index.html` combines the four atlases and
`report_binned/index.html` displays the binned-age models. Both reports
include CSV exports. Set `REPORT_PDF=1` when launching to add PDFs.

## Combine atlas batches from different runs

Repeat `--lmm-run` and `--spearman-run` to include several saved batches in one
HTML/CSV report:

```bash
python3 cli/postprocessing/report.py \
  --lmm-run /path/to/hcp_and_yeo_lmm_batch \
  --lmm-run /path/to/cabnp_lmm_batch \
  --spearman-run /path/to/hcp_and_yeo_spearman_batch \
  --spearman-run /path/to/cabnp_spearman_batch \
  --output-dir /path/to/new_combined_report
```

The configured runner for the December 2026 HCP/Yeo and CAB-NP batches is:

```bash
bash /projects/p32903/Alex2/ect-workflow/runners/analysis/full/report_all_atlases.sh
```

It chooses a fresh `results/analysis/reports/all_atlases_<timestamp>/` directory
and prints the `index.html` location. Set `OUTPUT_DIR` to choose another fresh
destination; additional options such as `--pdf` pass through to the reporter.

Each analysis retains its atlas, statistic, model, sample counts, and source
provenance. The manifest records all supplied batch roots. Missing finalized
tables and differing source-master hashes remain visible as report warnings.
Repeated canonical roots and colliding analysis names within the same analysis
type are rejected. Optional FDR adjustment uses the complete combined report's
existing families, so including another batch can change adjusted p-values.

## Generate HTML and PDF together

The existing `simnibs_env` environment includes Matplotlib. Activate it and add
`--pdf` to the same command:

```bash
conda activate simnibs_env

python /projects/p32903/Alex2/ect-workflow/cli/postprocessing/report.py \
  --spearman-run /projects/p32903/Alex2/results/analysis/spearman_cgi_change_qoi/spearman_20261208_140516_5580307 \
  --lmm-run /projects/p32903/Alex2/results/analysis/lmm_cgi_change_qoi/lmm_20261208_145425_5586176 \
  --pdf
```

The fresh output directory contains both `index.html` and `report.pdf`, along
with the full CSV exports. The HTML includes a link to the PDF. No browser,
display, or additional model fitting is required. HTML/CSV generation without
`--pdf` continues to use only the Python standard library.

The PDF is a static companion report. It contains the run inventory, validity
diagnostics, every Spearman result meeting the ordinary p-value cutoff,
significant regression coefficients for the selected terms, full ROI matrices
including nonsignificant and failed results, and provenance. Tables and
matrices paginate rather than truncate. All exact results and other regression
terms remain in the CSV/HTML outputs.

By default, PDF regression sections focus on `E` and `E:ef_sf`. For other saved
formulas, supply exact coefficient names, for example
`--pdf-terms E age`. The generation-time `--alpha` sets the PDF significance
cutoff; subsequent HTML filter changes do not change the already generated
PDF. PDF significance selection uses ordinary p-values even when optional
FDR-adjusted values are also available.

Printing the interactive HTML directly prints the active view and its current
table page. Use `--pdf` for a report covering all saved configurations.

## Review workflow

Start with **Overview** to check completed analyses, sample counts, valid and
failed fits, and significance counts relative to the number of tests. Source
master hashes are compared between matching analysis entries. A mismatch is
reported prominently; the analyses remain available as separate results.

The HTML **Run inventory** table and its summary counts update with the active
filters. Regression sex treatment and coefficient controls apply to regression
rows; raw/scaled and permutation controls apply to Spearman rows. Changing the
cutoff updates significance counts immediately. Enable **Show significant
results only** to restrict the inventory to qualifying results and omit empty
groups. **Export filtered inventory CSV** exports exactly that selection.

Saved CSV/PDF exports and whole-run diagnostic notes continue to describe the
complete generated report. The **Provenance** view disables filters because
its source records describe the full input runs. ROI detail dialogs explicitly
show all saved configurations for the selected ROI.

Use the **Spearman** and **Regression** tables to filter atlas, ROI summary
method, simulation model, step, threshold, and ROI. Tables are paginated so
all results remain accessible. Normalization methods and divisor columns
remain distinct configuration values. Relevant dimensions remain separate:

- Spearman has a raw/scaled selector and shows ordinary and permutation
  p-values separately.
- Regression has a sex-model selector and a coefficient-term selector.
  `E` and `E:ef_sf` are distinct terms.
- Simulation model, such as `skin_single`, is distinct from the treatment of
  sex in the regression model.
- The LMM workflow uses unscaled ROI values and the `E:ef_sf` interaction;
  it does not create a second scaled feature family.

Use the **ROI matrix** to compare configurations within one atlas. Rows
identify ROIs and columns identify configurations. Effect direction and
magnitude, significance, missing values, and failed fits should be read
together. Select a cell to inspect that ROI/configuration's saved details.
Spearman correlation and regression coefficients use separate effect scales.

The **Provenance** view identifies source runs, tables, and master hashes.
Filtered tables can be downloaded as CSVs; full consolidated tables remain
available beside the report.

## Fit validity and model interpretation

The report retains every row from `fit_status.csv`, including failed fits
whose `converged` field is true. Coefficients are joined onto that full fit
inventory so a missing coefficient does not make an attempted ROI fit
disappear. Convergence alone does not establish valid coefficient inference.

Coefficient inference, AIC eligibility, and provisional AIC status are
separate fields. A fit can have unavailable coefficient inference and still
have an eligible, provisional likelihood comparison. Null-model rows remain
in the AIC export but are excluded from ROI-result counts. Negative
`delta_aic_vs_null` values favor the full model over its saved null model;
this quantity is candidate AIC minus null AIC.

Optional upstream full/null F/J comparisons are saved separately from these
coefficient and AIC results. The complete `lmm_fits.csv` export retains additive
`comparison_*` fields from `fit_status.csv`; the current HTML tables do not yet
display these statistics. The additional `model_comparisons.csv` sidecar does
not add duplicate report rows. Comparison p-values are not coefficient p-values
and do not enter the report's coefficient FDR families. Older runs without
comparison fields remain readable.

For identity-link presets, the fixed-sex variant uses OLS with sex as a fixed
covariate. Log-link presets fit a positive conditional mean by Gaussian ML.
The random-sex variants use a sex random intercept. These labels
do not imply a patient random effect; inspect the saved formula and
`patient_random_effect` metadata for each run.

When `E:ef_sf` is present and neither variable is centered, the `E`
coefficient is the E slope at `ef_sf = 0`. At scale factor `s`, the conditional
slope is `beta_E + s * beta_E:ef_sf`. The report does not construct confidence
intervals for that derived slope from individual coefficient intervals;
those calculations require the coefficient covariance. An unadjusted
Spearman correlation and a covariate-adjusted regression coefficient answer
different questions.

## Significance and optional multiple-testing adjustment

Ordinary `p_value <= alpha` is the default significance criterion. Permutation
p-values are displayed and counted separately. No p-values are recomputed.

With `--fdr-method bh` or `--fdr-method by`, the report also calculates adjusted
p-values from complete families of available valid tests:

- Spearman: one family per outcome and source field, across all included
  masters, configurations, and value families. Ordinary and permutation
  p-values are adjusted separately.
- Regression: one family per outcome, source field, and coefficient term,
  across all included masters, configurations, and sex-model variants with
  valid coefficient inference.

Families are fixed when the report is generated. Browser filters do not
recalculate adjusted p-values or narrow their correction scope. Missing or
invalid p-values remain unavailable and are not imputed. The manifest records
the selected procedure and scope. `bh` is Benjamini-Hochberg; `by` is the more
conservative Benjamini-Yekutieli procedure, which allows arbitrary dependence.

ROI stability summaries describe the number of valid configurations, effect
directions and ranges, and significance counts. Related simulation settings
are sensitivity analyses, not independent replications. Counts alone should
not rank atlases with different numbers of ROIs, and ROI identities are not
automatically matched across atlases.

## Saved files

| File | Contents |
| --- | --- |
| `index.html` | Offline report with filters, tables, matrix, quality indicators, and provenance |
| `spearman.csv` | Consolidated correlation results, including nonsignificant rows |
| `lmm_fits.csv` | Complete fit inventory with validity diagnostics and available AIC comparison fields |
| `lmm_coefficients.csv` | Consolidated coefficient rows, retaining terms and confidence intervals |
| `lmm_aic.csv` | Consolidated AIC comparisons, including null rows and eligibility flags |
| `overview.csv` | Counts by analysis type, master, and applicable sex-model variant |
| `roi_stability.csv` | Descriptive ROI sensitivity summaries across configurations |
| `provenance.csv` | Source analyses and master provenance |
| `manifest.json` | Settings, counts, warnings, and source/output hashes |
| `report.pdf` | Optional static report, generated with `--pdf` |

Only final aggregate files are ingested. Spearman's `spearman_raw.csv` and
`spearman_scaled.csv` duplicate rows already present in `spearman.csv` and are
not loaded again. LMM's intermediate `fits/` tables are likewise excluded.
Duplicate result keys are rejected rather than silently counted twice.
