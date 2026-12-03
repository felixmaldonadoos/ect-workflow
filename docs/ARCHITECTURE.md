# Structure and migration

## Choosing a location

Put functions and classes that another workflow can import in `src/`. Libraries accept inputs as parameters, never import configured runners, and never execute a pipeline on import. Scientific workflow orchestration remains a library when it accepts its inputs as parameters.

Put reusable execution interfaces in `cli/`, regardless of language. This includes Python argument parsing, parameterized shell submitters, and intermediate Slurm workers shared by different implementations. Keep parsing, process setup, and dispatch here; keep calculations in `src/`.

Put configured implementations in `runners/`. Scripts choosing study workbooks, subject exclusions, model combinations, or cluster orchestration belong here. Earlier configured analyses remain in `runners/analysis/legacy/`.

## Libraries

| Package/module | Responsibility |
| --- | --- |
| `simnibs_parcel_analysis` | Clinical/session matching, mesh and atlas extraction, parcel summaries, PCA, course models, and QC. |
| `nifti_pca` | Voxel-space input preparation, PCA, correlations, plots, and workflow orchestration. |
| `series_models` | Series/ROI/PC model preparation, fitting, saved-fit plots, null models, and AIC comparison. |
| `networks` | Yeo2011 ROI extraction, normalization, correlations, and map rendering. |
| `ect_workflow` | Shared utilities without scientific dependency imports. |
| `analysis_paths` | Results-directory validation and LMM output namespaces. |

Existing package names remain importable. `simnibs_parcel_pca` retains its previous compatibility API. The former example modules containing all-atlas implementations are now `simnibs_parcel_analysis.atlas_workflow` and `simnibs_parcel_analysis.global_e`.

## Migration

| Previous location | Current location |
| --- | --- |
| `05_analysis/{simnibs_parcel_analysis,nifti_pca,series_models}/` | `src/` with the same package names |
| `05_analysis/analysis_paths.py` | `src/analysis_paths.py` |
| `05_analysis/networks/*.py` | Functions in `src/networks/`; commands in `cli/yeo2011/` |
| `05_analysis/run_series_*.py`, `run_mni_nifti_pca.py` | `cli/` |
| Generic NIfTI/series submitters and workers | `cli/slurm/` |
| Configured all-model/AIC launchers | `runners/analysis/series_models/` |
| `05_analysis/old/` | Configured scripts in `runners/analysis/legacy/`; generic LMM/course commands in `cli/` |
| `03_meshing/`, `04_postprocessing/` | Reusable commands in `cli/meshing/` and `cli/postprocessing/`; configured launchers in `runners/` |
| `05_analysis/example_usage*.py` | Implementations in the package; usage outlines in `examples/` |
| Tests, notebooks, and READMEs under `05_analysis/` | Root `tests/`, `notebooks/`, and `docs/` |
| `subject_scan_map.json`, `mesh_tags_skin_single.csv` | `resources/config/` |
| Network MNI background image | `resources/templates/MNI152_T1_1mm.nii.gz` |
| Root patch files | `archive/patches/` |

Update external scripts and scheduled jobs invoking old paths. The new locations replace the old directory entry points. Notebook outputs represent previous runs. Rerun cells in the scientific environment to produce new results.

## Execution and resources

Python commands use `cli/_bootstrap.py` to find local libraries independently of the caller's working directory. Submitters resolve command/worker paths before passing work to Slurm, whose execution copy may live in a spool directory.

Analysis artifacts belong under an absolute `RESULTS_DIR` outside the source repository. Legacy job logs now default to `$RESULTS_DIR/legacy/` under the workflow name. The legacy LMM runner uses `$RESULTS_DIR/legacy/lmm` unless `OUTPUT_ROOT` is supplied. Clinical workbooks and simulation outputs live outside the repository. Large NIfTI assets are ignored by Git and must be provisioned on a fresh checkout.

The volume sample-count diagnostic has a generic command at `cli/diagnostics/check_volume_roi_sample_counts.py`. Its configured legacy launcher now requires `--model-type` and `--analysis-mode`; the earlier file imported configuration names that did not exist. Negative-field diagnostics take an HDF5 path instead of opening a fixed subject at import time.
