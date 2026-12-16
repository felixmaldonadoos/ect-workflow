# Course-level fsaverage population maps

`build_group_msh.py` computes a vertexwise mean and population standard deviation
of the raw `magnE_mean` field across acute treatment courses. Its input is an
existing clinical master, with one recorded representative-session mesh per
course and simulation configuration. It uses that mesh assignment directly.

Datasets are combined by default. Groups are
`asf × model_type_dir × step × threshold`; `dataset_root` is retained as source
provenance. Electrode placement does not define a group. Each
`(person_id, series_num)` is one contribution: different courses from the same
patient count separately, including courses that share the same mesh. Reading
a shared mesh once does not reduce N. The calculation pools the course maps
directly, so each dataset's
contribution depends on its course count. No `ef_sf` scaling, normalization, or
additional clinical selection is applied. Review flags and placement fallbacks
remain in the membership record.

The SD uses denominator N (`ddof=0`); a singleton group has SD zero. This measures
variation across course maps and is distinct from simulation uncertainty stored
in the input field `magnE_std`.

## Validate the clinical master

Run the preflight with the SimNIBS environment's Python. A dry run validates CSV
identities and existing mesh paths, prints configuration counts, and does not
load mesh data or write results.

```bash
FSAVERAGE_DIR=/projects/p32903/Alex2/ect-workflow/cli/postprocessing/fsaverage
MASTER=/projects/p32903/Alex2/results/clinical_masters/masters_20261208_122057_5572368/hcp/hcp_20261208/clinical/magnE_mean_clinical_master.csv

/home/vum3263/software/miniconda3/envs/simnibs_env/bin/python -B \
    "$FSAVERAGE_DIR/build_group_msh.py" --master-path "$MASTER" --dry-run
```

This example master produces 12 combined groups, each with 35 acute courses
from 26 patients and 27 distinct meshes. The original dataset contributes 16
courses and SynthSR contributes 19. The previous run at
`/projects/p32903/Alex2/results/analysis/fsaverage/population_20261210_132003`
contains 24 separate-dataset groups; rerunning creates new combined outputs.

## Submit the calculation

```bash
sbatch "$FSAVERAGE_DIR/build_group_msh.sh" \
    --master-path "$MASTER" \
    --results-root /projects/p32903/Alex2/results/analysis/fsaverage
```

The batch script requests account `p32903`, partition `short`, one CPU, 3 GB
memory, and 25 minutes. Slurm writes its usual `slurm-JOBID.out` log in the
submission directory. It initializes conda using
`$HOME/software/miniconda3/etc/profile.d/conda.sh` and activates `simnibs_env`.
Set `CONDA_INIT_SCRIPT` or `SIMNIBS_CONDA_ENV` to change those settings, or set
`SIMNIBS_PYTHON` to the desired interpreter to skip conda activation.

The script defaults to the repository's canonical runner directory, since Slurm
executes a spooled script copy. Set `FSAVERAGE_SCRIPT_DIR` before submission when
using another checkout. All Python arguments are forwarded unchanged.

For direct execution in an appropriate environment, run the Python command
above without `--dry-run`. Use `--field-name` to select another finite scalar
nodal field; the master must identify that field. Output field names follow
the configuration naming described below, independently of the selected input
field.

## Results

Each execution creates a unique run directory beneath `--results-root` and
writes a single `population_fsavg.msh` containing all configurations for easy
visualization. Each configuration contributes a mean and population-SD nodal
field, named by joining its `asf`, `model_type_dir`, `step`, and `threshold`
values with underscores, followed by `_mean` or `_std`. For example:

- `asf_5_skin_double_step_0_80_mean`
- `asf_5_skin_double_step_0_80_std`

The example master therefore produces one mesh with 24 nodal fields across
12 combined configurations. Select the desired field in your mesh viewer.

`group_summary.csv` records the grouping columns, course count, patient count,
distinct-mesh count, and exact `mean_field` and `std_field` names for each
configuration. Every row's `mesh_path` is `population_fsavg.msh`, relative to
the run directory. Combined rows use `dataset_root="all_datasets"` and
`dataset_mode="pooled"`. The JSON columns
`source_dataset_roots` and `source_dataset_counts` preserve dataset names and
their course, patient, and distinct-mesh counts.
`membership.csv` traces the contributing courses, original `dataset_root`
values, and recorded mesh assignments. `manifest.json` records source
provenance, pooled grouping settings, and structured dataset details and field
names for each group. Its `outputs.mesh` identifies the shared mesh and
`settings.output_layout` is `"single_mesh"`; its completion status identifies a
finished run.

Missing meshes, duplicate course/configuration identities (including the same
course in different datasets), invalid course numbers, missing or nonfinite
scalar values, and incompatible fsaverage geometry cause an explicit error.
Mesh geometry and vertex ordering are validated during calculation, after the
dry-run path checks, so every output field uses the same fsaverage node
alignment.
