# CAB-NP volume master runner

Run `bash runners/analysis/cabnp/run.sh --dry-run` from the repository root to inspect the stage commands and Slurm submission. Omit `--dry-run` to submit, or use `--local` within an appropriate allocation.

To write `mean`, `trimmean_5`, and `percentile_95` masters in one extraction job:

```bash
bash runners/analysis/cabnp/run.sh --dry-run \
  --roi-methods mean trimmean percentile --trim-percent 5 --percentile 95
```

Use `--clinical-master` and `--simulation-summary` to reuse saved ROI-free inputs. All requested statistics share each mesh read, and the fresh run's `masters.tsv` lists their separate clinical masters. The linked workflow documentation includes a command reusing job 7029616's inputs and explains the numerical definitions and output paths.

See [the CAB-NP workflow documentation](../../../cli/postprocessing/cabnp/README.md) for input overrides, reusable preparation/extraction stages, output schema, explicit parcel exclusions, and validation.
