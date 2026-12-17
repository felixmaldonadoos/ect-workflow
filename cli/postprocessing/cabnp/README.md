# CAB-NP native volumetric clinical masters

Measure the **358 volumetric parcels** in the canonical CAB-NP atlas, including subcortex, cerebellum, and brainstem, using native whole-head meshes and existing CHARM registrations. Cortical measurements, coefficient-map exports, and model fitting are separate workflows.

## Configured workflow

From the repository root:

```bash
bash runners/analysis/cabnp/run.sh --dry-run
bash runners/analysis/cabnp/run.sh
# Within an appropriate existing allocation:
bash runners/analysis/cabnp/run.sh --local
```

Default submission: one Slurm job, one CPU, 32G RAM, three hours, partition `short`, account `p32903`. Extraction is serial. Whole-head files can be several GB; measure representative runs before selecting a large inventory. Override submission with `CABNP_CPUS`, `CABNP_MEM`, `CABNP_TIME`, `CABNP_PARTITION`, `CABNP_ACCOUNT`, `CABNP_JOB_NAME`, and `CABNP_LOG_DIR`.

Default inputs are the project results query, configured clinical workbook, bundled scan map, and canonical CAB-NP parcel CIFTI/key. Override `CABNP_QUERY_PATH`, `CABNP_CLINICAL_PATH`, `CABNP_SUBJECT_SCAN_MAP` (empty disables), `CABNP_ATLAS_PATH`, `CABNP_LUT_PATH`, and `CABNP_FIELD_NAME`. Use `SIMNIBS_PYTHON` or `CONDA_INIT_SCRIPT`/`SIMNIBS_CONDA_ENV` for environment setup.

Fresh runs are saved beneath `/projects/p32903/Alex2/results/clinical_masters/cabnp_volume`; override `CABNP_RESULTS_ROOT`. `CABNP_CACHE_DIR` selects anatomical label-cache storage. The query/catalog is not refreshed automatically.

Filter during preparation with repeated `--query-filter COLUMN=VALUE`. Repeated values within a column use OR; columns use AND:

```bash
bash runners/analysis/cabnp/run.sh --dry-run --query-filter model_type_dir=skin_double --query-filter step=step_0
```

All artifact types can remain in the query. Preparation selects whole-head anchors without multiplying clinical observations by file count. Competing historical runs require explicit selection, such as `--query-filter sim_result=YYYYMMDD_HHMMSS`; there is no implicit latest-run choice.

## Independent stages

Activate `simnibs_env`. Commands can also be invoked by absolute script path from another directory.

```bash
python -B cli/postprocessing/cabnp/prepare_inputs.py --query-path /path/query.csv --clinical-path /path/clinical.xlsx --subject-scan-map resources/config/subject_scan_map.json --output-dir /path/new_inputs
python -B cli/postprocessing/cabnp/extract_roi_values.py --simulation-summary /path/new_inputs/simulation_summary.csv --query-path /path/refreshed_query.csv --output-dir /path/new_extraction
python -B cli/postprocessing/cabnp/prep_clinical_table.py --clinical-master /path/new_inputs/clinical_master.csv --qoi-path /path/new_extraction/magnE_mean_all.csv --output-dir /path/new_clinical
```

Preparation writes `clinical_master.csv` without ROIs, `simulation_summary.csv`, matching/unassigned-course audits, a complete query snapshot, and input hashes. Existing clinical eligibility, session-2 settings, scan selection, dataset membership, BL/BT fallback, and `ef_sf` rules are preserved. Ages remain as recorded in the workbook.

Extraction uses pinned simulation identities. A refreshed query may add files/runs, but cannot silently change a saved assignment, mesh path, or anatomical model. Generate new prepared inputs when deliberately selecting different runs. Final assembly never rereads the workbook or repeats clinical matching.

To reuse prepared inputs in the runner, set both `CABNP_CLINICAL_MASTER` and `CABNP_SIMULATION_SUMMARY`; preparation is skipped. Preparation query filters are not accepted in this mode.

## Additional ROI statistics

The default remains `mean`. Use the same method arguments as the HCP/Yeo workflow to produce all three summaries in one mesh-reading pass:

```bash
PREVIOUS=/projects/p32903/Alex2/results/clinical_masters/cabnp_volume/cabnp_20261215_122402_571859124_local
bash runners/analysis/cabnp/run.sh --dry-run \
  --clinical-master "$PREVIOUS/inputs/clinical_master.csv" \
  --simulation-summary "$PREVIOUS/inputs/simulation_summary.csv" \
  --query-path "$PREVIOUS/inputs/query_snapshot.csv" \
  --roi-methods mean trimmean percentile --trim-percent 5 --percentile 95
```

Remove `--dry-run` to submit. This reuses the completed run's clinical preparation and simulation selection, and writes a fresh run. The native E-field meshes must be reread: percentiles and trimmed means cannot be derived from stored parcel means. Each mesh and geometry mapping is loaded once for all requested statistics. Cache fingerprints include the extraction implementation, so geometry caches from an earlier implementation may be regenerated.

`--roi-methods trimmean percentile` requests only the two additional summaries. Environment equivalents are `CABNP_ROI_METHODS="mean trimmean percentile"`, `CABNP_TRIM_PERCENT=5`, and `CABNP_PERCENTILE=95`.

The shared HCP weighted-summary definitions are used, with native tetrahedron volumes as weights:

- `mean`: native-volume-weighted mean of finite GM/WM samples.
- `trimmean_5`: retain samples in the inclusive ordinary 5th–95th percentile interval, then calculate their native-volume-weighted mean. The percentage applies to each tail. Very small parcels can have no retained samples; these stay NaN with a separate diagnostic.
- `percentile_95`: ordinary, unweighted 95th percentile of finite GM/WM element values, using linear interpolation, matching the existing percentile convention.

The simulation configuration's threshold (`80`, `90`, or `95`) remains independent of `--percentile`.

Mean paths remain `extraction/` and `clinical/`. Additional outputs are written beneath `extraction/statistics/trimmean_5/`, `extraction/statistics/percentile_95/`, and the corresponding `clinical/statistics/` directories. Each statistic has its own master, labels, diagnostics, configurations, and readiness report. The run-root `masters.tsv` contains one `cabnp_volume` entry per requested statistic. Feature names and all 358 canonical parcel columns are preserved in each master, including missing measurements.

## Required fields and geometry

Each selected simulation needs a native whole-head `tdcs_uq_gpc.msh` with exactly one scalar ElementData `magnE_mean` (or the selected field) and matching `m2m_dir/toMNI/Conform2MNI_nonl.nii.gz`. HDF5 and E-field NIfTI exports are unnecessary. Keep `T1.nii.gz`, `final_tissues.nii.gz`, `settings.ini`, and `charm_log.html` for anatomical QC/provenance.

The CIFTI volume component supplies 358 noncontiguously numbered parcel keys. E-fields remain in native mesh space: transform tetrahedron barycenters to MNI coordinates, sample integer atlas labels by nearest neighbor, and weight means by native tetrahedral volume. Every parcel includes both WM tag 1 and GM tag 2, without distinguishing tissue classes in its mean. There is no GM-only or brainstem-specific inclusion rule. True zeros and signed finite values are retained; nonfinite samples are excluded with counts. Empty parcels retain NaN and a status. Native-to-MNI deformation bounds are checked before interpolation to avoid edge clamping.

Registration/atlas/grid fingerprints and geometry/topology/tissue hashes key caches. Cache entries contain anatomical assignments and weights, never field values. Atlas inputs are the matched canonical parcel CIFTI and LabelKey, not a network map or reordered/unmatched lookup.

## Output and downstream analyses

A configured run has `inputs/`, `extraction/`, and `clinical/` stages. The final directory contains `magnE_mean_clinical_master.csv`, adjacent `roi_labels.csv`, `configurations/`, `magnE_mean_all.csv`, matching/unassigned-course audits, ROI diagnostics, an exclusion audit, and a manifest. After structural and input-integrity validation, `masters.tsv` is copied to the run root. Model readiness is reported separately and does not prevent saving the master.

Features use `magnE_mean_lh.cabnp_<KEYVALUE>`, `magnE_mean_rh.cabnp_<KEYVALUE>`, and `magnE_mean_lr.cabnp_<KEYVALUE>`, plus `magnE_mean_scaled_* = raw * ef_sf`. All 180 left, 167 right, and 11 bilateral volume parcels are retained. Preparation preserves raw measurements (`normalization_method=none`) and passes the extraction's existing `volume_mean` through as `magnE_mean_brain_mean` when available. This reference is the volume-weighted mean across finite native GM/WM tetrahedra, including zeros and regions outside atlas coverage. It is the same for every ROI summary method. Older QOI tables without `volume_mean` remain supported for raw analysis. See [analysis-time normalization](../../../docs/ROI_STATISTICS.md#global-field-normalization-at-analysis-time) for raw/normalized batch comparisons.

`clinical/raw/` and the published master retain all 358 canonical ROIs by default. If a parcel has no sampled GM/WM tetrahedra, its mean remains NaN with diagnostics; the master and registry are still saved. Missing numeric fields are written as literal `NaN` in extraction, master, and configuration CSVs, including both raw and scaled ROI columns. Readers accept both these markers and older blank cells; neither means zero.

`readiness.json` uses the `per-feature` missing-value policy: missing ROI values are diagnosed without failing the whole master. Its `roi_availability` records partially observed, all-missing, and too-few-observation parcels within each pooled simulation configuration; the three-observation threshold describes correlation availability, not a guarantee that an LMM design is estimable. Invalid clinical covariates, infinite fields, and negative magnitudes remain readiness failures. All original rows and columns stay in the saved master.

Both generic analysis runners remain strict by default. Set `MISSING=per-feature` when submitting LMM or Spearman to analyze each ROI on its own available observations and retain explicit unavailable results for ROIs that cannot be estimated. No missing field is imputed and no ROI is removed from the input. Optional `--exclude-roi KEYVALUE` remains available for deliberate exclusions, which are recorded separately.

Pass the generated `masters.tsv` to the existing generic Spearman and LMM batch runners. The generic Spearman command uses the adjacent x-keyed label metadata; do not use the older HCP-specific atlas-annotation command for CAB-NP. Model preparation snapshots label metadata so standalone HTML/PDF reports preserve parcel names and bilateral identities. Statistical calculations and cohort hashes are unchanged.

## Validation

Run focused tests plus existing pipeline checks from the repo root:

```bash
python -B -m pytest -q cli/postprocessing/cabnp/tests tests/test_hcp_rois.py tests/test_hcp_correlations.py tests/test_hcp_lmm_workflow.py tests/test_master_correlations.py tests/test_master_registry.py tests/test_master_registry_runners.py tests/test_analysis_report.py tests/test_analysis_report_pdf.py
```

Before production extraction, inspect native anatomical overlays on representative original and SynthSR cases, manually check several weighted means, and record runtime/peak memory. CHARM and atlas reference provenance must be reviewed; matching affines alone does not establish anatomical registration accuracy. A complete extraction manifest describes numerical completion, not a substitute for anatomical QC.

## Current GM + WM pilot results (2026-12-15)

Every volumetric parcel now includes both GM and WM model classes. Each original/SynthSR pilot recovered all 35 parcels rejected by the old GM-only rule. Four independently recomputed volume-weighted means per case (including pallidum), plus 12 independent transformed-label point checks, passed.

| Case | Finite ROI means | Remaining parcels with no sampled support | Total ROI columns retained |
| --- | ---: | ---: | ---: |
| Original | 349 | 9 | 358 |
| SynthSR | 351 | 7 | 358 |

New artifacts are under `/projects/p32903/Alex2/results/clinical_masters/cabnp_volume/validation_20261215_gm_wm_pilot/`. The summary includes a comparison with the old policy and all recovered case/ROI records. Each case has official extraction outputs, native T1 overlay PNGs, a published `clinical/magnE_mean_clinical_master.csv`, and `clinical/masters.tsv`. Publication succeeds with all 358 raw and 358 scaled columns, preserving remaining NaNs. The combined `clinical_master_preview.csv` contains four real clinical rows. Model input requirements still apply when fitting, independently of saving these files.

## Earlier native pilot results (superseded tissue rule)

The initial GM-only-outside-brainstem rule was checked on one original and one SynthSR simulation. These historical results do not describe the current all-GM/WM policy. Each passed three independent weighted-mean checks (maximum difference 1.42e-14) and nine independent transformed-label point checks. Six native T1 overlay panels were reviewed per case with no obvious gross coordinate offset; this is not an independent validation of fine parcel boundaries or exact template identity.

| Case | Supported parcels | Missing atlas support | No included tissue | Full validation time | Peak RAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 314 / 358 | 9 | 35 | 52.0 s | 3.08 GiB |
| SynthSR | 316 / 358 | 7 | 35 | 27.2 s | 3.49 GiB |

Artifacts are under `/projects/p32903/Alex2/results/clinical_masters/cabnp_volume/validation_20261215_native_pilot/`. `native_pilot_summary.json` links both cases' diagnostics and overlays. `clinical_master_preview.csv` demonstrates the final schema on four real course/configuration rows, with 358 raw and 358 scaled features; missing parcels remain NaN and no analysis registry is published for this preview. `inputs/` contains the full reusable ROI-free preparation (420 rows, 324 pinned simulations).

Of these historical 44/42 empty parcels, 35 in each case contained WM-tagged samples rejected by the old rule. The current policy includes those samples. Remaining unsupported parcels stay NaN without blocking publication. Pilot coverage does not establish coverage across the entire cohort.

To validate another single case in a fresh output directory:

```bash
python -B cli/postprocessing/cabnp/validate_native.py --query-path /path/query.csv --dataset STU00225089 --output-dir /path/new_validation
```
