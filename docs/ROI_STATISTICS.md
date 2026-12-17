# ROI summary methods in clinical masters

The master builders support `mean`, `trimmean`, and `percentile`. **Mean remains
the default**, with its existing values, ROI column names, and output paths.
Each method produces a separate wide master with a `roi_statistic` descriptor,
for example `mean`, `trimmean_5`, or `percentile_95`.

## Build every method in one job

```bash
ROI_METHODS="mean trimmean percentile" \
TRIM_PERCENT=5 PERCENTILE=95 \
sbatch /projects/p32903/Alex2/ect-workflow/runners/postprocessing/make_clinical_master_all.sh
```

This produces nine masters: three summaries for Yeo2011, HCP parcels, and HCP
cortex groups. The clinical workbook, query, field, scan mapping, and optional
normalization remain shared. Source sampling is reused across methods; HCP
mesh extraction runs once for both spatial levels.

Without these settings, the job produces the original three mean masters.
`ROI_METHODS="percentile"` requests only percentile masters.

The Yeo clinical, HCP extraction, and HCP clinical Python commands accept
`--roi-methods mean trimmean percentile`, `--trim-percent 5`, and
`--percentile 95`. HCP clinical preparation consumes already-extracted tables;
pass the same settings used during extraction. Its `--qoi-path` can be the
usual root QOI filename even if mean was not requested. Omitting
`--roi-methods` there prepares the supplied table's own statistic.

The standalone master shell launchers and HCP extraction submitter also
accept the shared `ROI_METHODS`, `TRIM_PERCENT`, and `PERCENTILE` settings.

## Exact calculations

| Method | Yeo2011 | HCP parcel/cortex |
| --- | --- | --- |
| `mean` | Arithmetic mean of sampled voxels | Surface-area-weighted mean of sampled vertices |
| `trimmean_X` | Sort values, remove `floor(N*X/100)` from each tail, then arithmetic mean | Compute ordinary Xth and (100-X)th percentiles, retain values within those cutoffs inclusive, then surface-area-weighted mean |
| `percentile_X` | Ordinary Xth percentile | Ordinary Xth percentile, without area weighting or subsequent averaging |

Percentiles use linear interpolation. Trimming defaults to **5% per tail**;
the percentile defaults to **95**. Valid ranges are `0 <= trim percent < 50`
and `0 <= percentile <= 100`. Both parameters must be finite real numbers.

HCP trimming selects vertices by field values first, then applies area weights
to the retained mean. Tied boundary values stay together. Cortex statistics
use original vertices in the union of member parcels.

Yeo keeps sampling nonzero GM/WM field voxels intersecting each aligned ROI.
HCP retains its existing surface support, including zero-valued vertices.
Whole-voxel rounding can remove no samples in a small Yeo ROI. HCP value
cutoffs can leave no vertices in a tiny ROI; that result is missing, with an
empty-selection diagnostic, rather than a replacement mean.

## Outputs and normalization

Mean remains in each existing clinical output directory. Other methods are
placed under `statistics/<statistic_id>/` in that directory:

```text
clinical/
    magnE_mean_clinical_master.csv
    roi_labels.csv
    match_summary.csv
    manifest.json
    statistics/
        trimmean_5/magnE_mean_clinical_master.csv
        percentile_95/magnE_mean_clinical_master.csv
```

Yeo uses its existing Yeo directory in place of `clinical/`. HCP cortex uses
`clinical_cortex/` and its existing `_cortex_clinical_master.csv` filename.
Additional HCP extraction tables follow the same nested layout under the
extraction directory. Each clinical method has its own configuration tables,
matching/unassigned-series reports, labels, and manifest. The all-master job
writes `masters.tsv` listing each atlas, statistic, and master path.

`field_name=magnE_mean` still identifies the input simulation field. For
example, `magnE_mean_lh.Cont_Cing` contains the summary recorded by that file's
`roi_statistic`; ROI column names do not gain statistic suffixes.

Optional normalization divides the selected ROI statistic by the requested
joined non-ROI column; stimulation scaling follows. The whole-brain mean
retains its original definition for every method. Changing the ROI summary
does not change that normalization divisor.

## Correlations and LMM

Supply the generated `masters.tsv` to both analysis runners. They process
every listed master in TSV order and name outputs `<atlas>_<roi_statistic>`.
The same registry therefore selects matching inputs for Spearman and LMM,
without editing per-atlas paths in either runner. Existing feature selection
works for every method.

Generic Spearman groups by `roi_statistic` while pooling source datasets
within each method/configuration by default. LMM requires one statistic per
input master and rejects mixed-method inputs explicitly. Descriptors remain
in correlation outputs, LMM manifests, fit outputs, and AIC results. Older
masters without the descriptor are treated as `mean`.

Previous outputs are not overwritten. Build a fresh run to obtain the new
statistics and metadata.

## Global-field normalization at analysis time

Regression (fixed sex), mixed models (random sex), and generic Spearman accept
`--global-field-normalization as-is|raw|normalized`. The default `as-is` keeps
the representation saved by master preparation. `raw` requires unnormalized
inputs. `normalized` divides each selected field by that observation's
`<field_name>_brain_mean`; already normalized inputs using that same divisor
are reused. Inputs normalized by another divisor cannot be converted: supply
their original unnormalized master. Source CSVs and feature names are unchanged.

The batch runners, including named formula batches, accept
`GLOBAL_FIELD_NORMALIZATION=as-is|raw|normalized|both`. For example:

```bash
GLOBAL_FIELD_NORMALIZATION=both SEX_EFFECT=both \
  sbatch runners/analysis/lmm_cgi_change_qoi/run_lmm.sh /path/to/masters.tsv

GLOBAL_FIELD_NORMALIZATION=both \
  sbatch runners/analysis/spearman_cgi_change_qoi/run_correlations.sh /path/to/masters.tsv
```

`both` requires raw inputs and creates separate `_raw` and `_normalized`
analyses, with `_log` appended for log-link models. `masters.tsv` retains the
unique source list; `analyses.tsv` lists expanded analyses for report discovery.
The `normed_global_field` boolean records the effective representation in
results and reports, together with `normalization_method` and
`normalization_column`. It can be true for `as-is` if preparation already
normalized the source. Ambiguous historical report metadata remains unknown.

The global reference is atlas-specific: HCP uses an area-weighted cortical
surface mean; Yeo uses the mean of nonzero GM/WM field voxels; CAB-NP uses the
volume-weighted mean of all finite native GM/WM tetrahedra, including zeros
and regions outside atlas coverage. This divisor remains the mean when the ROI
summary is a trimmed mean or percentile. It is never a cohort-wide mean.

Models use `E = saved_ROI / global_mean`, then compute `E * ef_sf`.
Spearman divides the selected saved raw and/or scaled predictors by the
global mean, without applying stimulation scaling again. Normalization is
independent of Spearman's `--values raw|scaled|both` choice. Explicit features
and prefix selections retain their custom names and all selected predictors
are divided; clinical columns outside the selection remain unchanged.

Divisors must be real, finite and positive wherever a selected predictor is
present. Invalid divisors fail preparation even with per-feature missing-data
handling. All-missing or unmatched ROI rows keep the existing missing-data
policy. `--dry-run` validates Spearman inputs without writes or permutations.

New CAB-NP masters carry the existing extraction `volume_mean` as
`<field_name>_brain_mean`. Older QOI tables without it remain usable for raw
analysis. Rebuild older masters with the saved ROI-free clinical input and
original QOI through `cli/postprocessing/cabnp/prep_clinical_table.py` into a
fresh directory; no extraction or rematching is needed.
