# Meshing and postprocessing

Reusable commands are under `cli/meshing/` and `cli/postprocessing/`.
Dataset-specific launchers are under `runners/meshing/` and
`runners/postprocessing/`. Commands resolve companion scripts from their own
location, so they can be invoked from any working directory.

## CHARM meshes

`cli/meshing/run_charming_synthsr.sh` validates a subject CSV, then submits the
reusable one-subject `charming_synthsr.sh` worker. It accepts paths rather than
choosing a dataset. The CSV header is `subjid,additional_flags`; each subject
needs a T1 image and a matching FreeSurfer reconstruction.

```bash
bash cli/meshing/run_charming_synthsr.sh \
  --subjects-file /data/subjects.csv \
  --dataset-dir /data/mri/t1 \
  --subjects-dir /data/subjectsdir \
  --output-dir /results/m2ms \
  --settings-single /config/settings_skin_single.ini \
  --settings-double /config/settings_skin_double.ini \
  --models both --dry-run
```

Remove `--dry-run` to submit jobs. Settings may also be provided through
`CHARM_SETTINGS_SINGLE` and `CHARM_SETTINGS_DOUBLE`. The repository does not
include these site-specific INI files. Outputs are written to
`OUTPUT_DIR/skin_single/m2m_SUBJECT_ID` and
`OUTPUT_DIR/skin_double/m2m_SUBJECT_ID`; logs default to
`OUTPUT_DIR/logs/charm_synthsr`.

Workers need Slurm, Environment Modules, FreeSurfer, FSL, and a SimNIBS Conda
environment. Defaults are `freesurfer/8.1`, `fsl/6.0.7.8`, and `simnibs_env`.
Override `FREESURFER_MODULE`, `FSL_MODULE`, `SIMNIBS_CONDA_ENV`, and
`CONDA_INIT_SCRIPT` for another installation. Single-skin processing runs the
standard CHARM pipeline. Double-skin processing retains the existing label-13
skin-shell insertion and mesh rerun, with configurable shell thickness.

The configured NMHC launcher retains its two-millimetre shell and original
site settings defaults:

```bash
export DS_NMHC_ROOT=/absolute/path/to/nmhc
bash runners/meshing/run_nmhc_charming_synthsr.sh --dry-run
```

## FreeSurfer ROI statistics

`runners/postprocessing/submit_aparc_stats.sh` submits the four existing
original/SynthSR and single/double-skin combinations. Its configured paths can
be overridden with `ORG_RESULTS_DIR`, `ORG_SUBJECTS_DIR`,
`SYNTHSR_RESULTS_DIR`, and `SYNTHSR_SUBJECTS_DIR`. Lists and logs default to
`ORG_RESULTS_DIR/postprocessing/{lists,logs}`; set
`POSTPROCESSING_WORK_DIR` to choose another working directory. Set
`MAX_CONCURRENT` to change the default array concurrency of 25.

```bash
bash cli/postprocessing/check_scripts.sh
bash runners/postprocessing/submit_aparc_stats.sh
```

The reusable commands are:

- `build_subjvolumes_list.sh --parent-dir ROOT --output LIST`: discover
  `step_*/subject_volumes/tdcs_uq_gpc_magnE_mean.nii.gz` files.
- `aparc_asegstats_worker.slurm LIST ROOT SUBJECTS_DIR`: process one volume per
  Slurm array task using `mri_segstats`.
- `asegstats2table.slurm LIST ROOT`: collect complete worker outputs into
  per-step mean and standard-deviation tables under `ROOT/stats/`.

Workers load `FREESURFER_MODULE`, defaulting to `freesurfer/8.1`. They retain
the existing field-to-segmentation resampling behavior and use Slurm-local
scratch when the image grids differ. The configured submitter schedules table
collection only after every array task succeeds.

`runners/postprocessing/run_fix_broken_reconall.sh` retains the targeted
left-hemisphere Destrieux repair and its output check. It requires Slurm and
Singularity. `SUBJECT_ID`, `SUBJECTS_DIR`, and `CONTAINER_PATH` can override
the original subject, dataset, and FreeSurfer container settings.

## EEG-cap distances

```bash
python cli/diagnostics/eeg_distances.py /data/EEG10-10_UI_Jurak_2007.csv
```

This prints FT7 and FT8 distances to Fpz in millimetres. Use `--centres` and
`--reference` for other labels. It measures coordinate distances; scalp
intersection is not part of this calculation. Reusable CSV parsing and
distance functions live in `simnibs_parcel_analysis.eeg_positions`.
