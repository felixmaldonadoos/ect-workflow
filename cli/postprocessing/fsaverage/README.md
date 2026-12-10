# Course-level fsaverage population maps

`build_group_msh.py` computes a vertexwise mean and population standard deviation
of the raw `magnE_mean` field across acute treatment courses. Its input is an
existing clinical master, with one recorded representative-session mesh per
course and simulation configuration. It uses that mesh assignment directly.

Groups are `asf × dataset_root × model_type_dir × step × threshold`.
Electrode placement does not define a group. Each `(person_id, series_num)` is
one contribution: different courses from the same patient count separately,
including courses that share the same mesh. Reading a shared mesh once does not
reduce N. No `ef_sf` scaling, normalization, or additional clinical selection is
applied. Review flags and placement fallbacks remain in the membership record.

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

This example master contains 24 groups: 12 original-dataset groups with
N=16 courses each and 12 SynthSR groups with N=19 courses each. Across the
datasets, the master represents 35 acute courses from 26 patients.

## Submit the calculation

```bash
sbatch "$FSAVERAGE_DIR/build_group_msh.sh" \
    --master-path "$MASTER" \
    --results-root /projects/p32903/Alex2/results/fsaverage
```

The batch script requests account `p32903`, partition `short`, one CPU, 8 GB
memory, and 50 minutes. Slurm writes its usual `slurm-JOBID.out` log in the
submission directory. It initializes conda using
`$HOME/software/miniconda3/etc/profile.d/conda.sh` and activates `simnibs_env`.
Set `CONDA_INIT_SCRIPT` or `SIMNIBS_CONDA_ENV` to change those settings, or set
`SIMNIBS_PYTHON` to the desired interpreter to skip conda activation.

The script defaults to the repository's canonical runner directory, since Slurm
executes a spooled script copy. Set `FSAVERAGE_SCRIPT_DIR` before submission when
using another checkout. All Python arguments are forwarded unchanged.

For direct execution in an appropriate environment, run the Python command
above without `--dry-run`. Use `--field-name` to select another finite scalar
nodal field; the master must identify that field. Output field names follow the
selected input field name.

## Results

Each execution creates a unique run directory beneath `--results-root` and
writes one fsaverage mesh per configuration. For the default input field, the
two output nodal fields are:

- `magnE_mean_population_mean`
- `magnE_mean_population_std`

`group_summary.csv` records the grouping columns, course count, patient count,
distinct-mesh count, and output mesh path for each configuration. Mesh paths
such as `groups/group_001/group_fsavg.msh` are relative to the run directory.
`membership.csv` traces the contributing courses and recorded mesh assignments.
`manifest.json` records source provenance and calculation settings;
its completion status identifies a finished run.

Missing meshes, duplicate course/configuration identities, invalid course
numbers, missing or nonfinite scalar values, and incompatible fsaverage
geometry cause an explicit error. Mesh geometry and vertex ordering are
validated during calculation, after the dry-run path checks.
