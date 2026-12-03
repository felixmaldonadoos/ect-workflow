# Session tables and simulation matching

`simnibs_parcel_analysis.utils.prepare_session_file_table.map_session_files()` attaches one simulation file to each clinical session using that session's placement. It preserves the original rows, columns, and index. Filter the query to the intended model, step, dataset, and file type. Multiple modeled scans require an explicit subject-to-scan map. Ambiguous simulation runs raise errors.

The reusable command is:

```bash
python cli/prepare_session_file_table.py \
    --clinical-file /path/to/clinical.xlsx \
    --session-sheet stimulus \
    --query-path /path/to/query.csv \
    --filename tdcs_uq_gpc.hdf5 \
    --model-type skin_double --step step_2 \
    --subject-scan-map resources/config/subject_scan_map.json \
    --output /path/to/results/session_file_table.csv
```

Use `--query-filter COLUMN=VALUE` for additional selection. `--placement-alias BT=BL` explicitly aliases placement labels; they otherwise remain distinct. `--check-files` verifies matched files exist. `--include-provenance` adds matching details, while the default adds only `full_file_path`. Existing output requires `--overwrite`.

For Python usage:

```python
from simnibs_parcel_analysis.utils.prepare_session_file_table import map_session_files

mapped = map_session_files(
    sessions,
    query=filtered_query,
    filename="tdcs_uq_gpc.hdf5",
    subject_scan_map="resources/config/subject_scan_map.json",
)
```

`simnibs_parcel_analysis.session_table.build_session_table()` assembles a table after ROI extraction and scaling. Supply validated sessions and a `SessionFields` object from `simnibs_parcel_analysis.lmm`. Raw and scaled matrices must have the same session IDs and ROI labels. Scaled values must equal raw values multiplied by the same session's `ef_sf`. The function preserves metadata and emits `EF_roi__<ROI>` and `EF_scaled__<ROI>` columns.

```python
from simnibs_parcel_analysis.session_table import build_session_table

table = build_session_table(
    sessions, fields, model_type="skin_double", simulation_type="adaptive",
)
table.to_csv("/path/to/results/session_table.csv", index=False)
```

The scaling index is `pulse_width_ms * frequency_hz * percent_charge`. It is not measured charge in mC or a physical field-amplitude calibration. Repeated sessions may share raw simulated fields while having different scaled values. Course aggregation and outcome modeling are separate operations; see [LMM_README.md](LMM_README.md).

The previous documentation referenced a `prepare_session_table.py` executable absent from the repository. The interfaces above describe the available implementation.
