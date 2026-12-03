# November Yeo2011 audit jobs

These configured study jobs live in `runners/analysis/yeo2011/`. Reusable commands
and workers live in `cli/yeo2011/`; numerical functions live in `src/networks/`.
For ordinary dataset runs, use the configured `run.sh` or the generic submission
wrapper described in [README.md](README.md).

Configure the three job files with a fresh analysis name and matching log paths
before another run. For example, use:

```text
/projects/p32903/Alex2/results/mni_yeo2011_nov17/mni_yeo2011_roi_gmwm_support_debug
```

The checked-in job settings currently point to the completed
`mni_yeo2011_roi_gmwm_support_slurm` run. Its existing-master and frozen-input
guards prevent overwriting it; update the settings before using this example.

The repository supplies `freeze_yeo2011_provenance.py`; Git metadata is optional
and file hashing remains required. `module load git` is attempted without
aborting the job if the module is unavailable.
The completed `mni_yeo2011_roi_gmwm_support` run supplies read-only copies of
the one-time numerical audit scripts. The historical `mni_yeo2011_no_brainmask`
run supplies the comparison baseline. These audits expect the same November
cohort: 35 treatment series, 26 people, 108 images, 51 ROIs, four configurations.

| Job | Work |
| --- | --- |
| `run_mni_yeo2011_analysis_job.sh` | Freeze provenance, check legacy image calculations, build raw/normalized masters and correlations, check the candidate master against the image oracle. |
| `run_mni_yeo2011_plots_job.sh` | Array task 0 plots raw results; task 1 plots normalized results. Each task generates 64 map sets. |
| `run_mni_yeo2011_audit_job.sh` | Optional independent rank, correlation, permutation, and full-map checks; paired comparison CSVs and figures. |

All jobs request account `p32903`, partition `short`, one CPU, 4 GB RAM, and
30 minutes. They activate the existing `simnibs_env`. No jobs are submitted
by these files themselves.

Submit manually from the configured runner directory:

```bash
cd /projects/p32903/Alex2/ect-workflow/runners/analysis/yeo2011

# First configure all three files for the fresh _debug run shown above.
# Slurm opens logs before the batch script starts.
mkdir -p /projects/p32903/Alex2/results/mni_yeo2011_nov17/mni_yeo2011_roi_gmwm_support_debug/logs

analysis_job=$(sbatch --parsable run_mni_yeo2011_analysis_job.sh --debug)
plots_job=$(sbatch --parsable --dependency=afterok:"$analysis_job" run_mni_yeo2011_plots_job.sh)
sbatch --dependency=afterok:"$plots_job" run_mni_yeo2011_audit_job.sh
```

The plotting array waits for successful analysis. The audit waits for both
plotting array tasks to succeed. You can also submit each file separately after
its prerequisites have finished.

`--debug` is optional and off by default. The analysis job carries it through
`YEO_DEBUG=1` to the preparation stage only. It saves one PNG per unique input
(108 for this cohort) plus a manifest under the fresh run's
`debug/roi_extraction/`, with source-path hashes preventing filename collisions.
The two rows show the full GM/WM input and the atlas-intersected nonzero sampled
field, each with aligned ROI outlines, at `x=0`, `y=-20`, `z=20` mm. Both rows
use the same raw field scale within that PNG, with limits from the full input
including zero, and no anatomical template. These diagnostics
precede CSV-only normalization. Requested PNG failures fail the analysis job.
Omit `--debug` to generate the usual tables without these diagnostics; the
separate plotting array still generates the correlation maps.

Outputs are in `data/`, `plots/`, `evaluation/`, and `logs/` inside the new run.
The audit summary is `evaluation/comparison_summary.json`; hash verification is
`evaluation/post_run_hash_check.json`. The staged audit scripts are also hashed
in `evaluation/audit_scripts.sha256` and verified by the audit job.

Before changing the run location, update `RESULTS_DIR`, `ANALYSIS_NAME`, and
the absolute `#SBATCH --output`/`--error` paths consistently in all three files,
then create the new log directory. The one-time audits require the November
baseline and audit-source directories referenced by the analysis job.

The analysis job refuses an existing master or frozen input manifest, preserving
the audit scripts associated with that freeze. Each plotting task refuses an
existing completed plot manifest. Use a fresh analysis name for another full run.
