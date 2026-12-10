#!/usr/bin/env python3
"""Attach extracted HCP ROI values to clinical treatment-series information."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _bootstrap import configure_imports

configure_imports()

import pandas as pd

from simnibs_parcel_analysis.hcp_clinical import (
    CONFIGURATION_COLUMNS,
    SERIES_COLUMNS,
    build_clinical_tables,
    dataset_participants,
)
from simnibs_parcel_analysis.hcp_labels import annotate_hcp_regions, load_hcp_region_labels
from simnibs_parcel_analysis.hcp_rois import resolve_roi_level
from simnibs_parcel_analysis.roi_statistics import (
    resolve_roi_statistic, resolve_roi_statistics, statistic_directory,
)
from simnibs_parcel_analysis.utils.loader import (
    load_course_data,
    load_stimulation_data,
)
from simnibs_parcel_analysis.utils.prepare_session_file_table import read_table


MATCH_STATUSES = (
    'matched',
    'matched_bl_bt_fallback',
    'missing_session2',
    'missing_simulation',
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--qoi-path', type=Path, required=True,
                        help='Parcel or cortex ROI CSV produced by extract_roi_values.py.')
    parser.add_argument('--clinical-path', type=Path, required=True,
                        help='CGI workbook containing Sheet1 and stimulus.')
    parser.add_argument('--field-name', default='magnE_mean',
                        help='Original mesh field name, preserved in ROI column names.')
    parser.add_argument('--subject-scan-map', type=Path,
                        help='Optional JSON mapping of person IDs to modeled scan IDs.')
    parser.add_argument('--region-labels', type=Path,
                        help='Atlas metadata CSV for roi_labels.csv; default uses '
                             'HCP_REGION_LABELS_PATH or the bundled HCP atlas.')
    parser.add_argument('--normalization-column',
                        help='Divide ROI values by this numeric non-ROI column after the clinical '
                             'join, before stimulation scaling (for example magnE_mean_brain_mean).')
    parser.add_argument('--output-dir', type=Path,
                        help='New output directory; existing directories are never overwritten.')
    parser.add_argument('--roi-methods', nargs='+', choices=('mean', 'trimmean', 'percentile'),
                        help='Prepare these already-extracted summaries; omitted prepares the supplied QOI statistic.')
    parser.add_argument('--trim-percent', type=float, default=5)
    parser.add_argument('--percentile', type=float, default=95)
    args = parser.parse_args(argv)
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', args.field_name):
        parser.error('--field-name must be a nonempty field identifier without path separators.')
    if args.normalization_column is not None and (
        not args.normalization_column
        or args.normalization_column != args.normalization_column.strip()
    ):
        parser.error('--normalization-column must be a nonempty column name without surrounding whitespace.')
    try:
        resolve_roi_statistics(args.roi_methods, args.trim_percent, args.percentile)
    except ValueError as error:
        parser.error(str(error))
    return args


def _create_output_dir(qoi_path, output_dir):
    if output_dir is not None:
        destination = output_dir.expanduser().absolute()
        destination.mkdir(parents=True, exist_ok=False)
        return destination

    base = qoi_path.expanduser().resolve().parent / f'clinical_{datetime.now():%Y%m%d_%H%M%S}'
    destination = base
    suffix = 1
    while True:
        try:
            destination.mkdir(parents=True)
            return destination
        except FileExistsError:
            destination = base.with_name(f'{base.name}_{suffix}')
            suffix += 1


def save_clinical_tables(
    tables, *, qoi_path, field_name, output_dir=None, unassigned_clinical_series=None,
    roi_level=None, normalization_column=None, region_labels_path=None,
    roi_statistic=None,
):
    """Save one validated run without replacing previous output files."""
    if not tables:
        raise ValueError('No clinical configuration tables to save.')

    master = pd.concat(tables.values(), ignore_index=True)
    requested_level = roi_level
    roi_level = resolve_roi_level(master, default="parcel" if roi_level is None else roi_level)
    if requested_level is not None and requested_level != roi_level:
        raise ValueError('Clinical tables and extracted input declare different roi_level values.')
    master["roi_level"] = roi_level
    statistic = resolve_roi_statistic(master, default=roi_statistic or 'mean')
    if roi_statistic is not None and statistic != roi_statistic:
        raise ValueError('Clinical tables and extraction declare different roi_statistic values.')
    master['roi_statistic'] = statistic
    normalization_metadata = {
        'normalization_method': 'none' if normalization_column is None else 'divide',
        'normalization_column': '' if normalization_column is None else normalization_column,
    }
    for column, expected in normalization_metadata.items():
        if column not in master or not master[column].eq(expected).all():
            raise ValueError(f'Clinical tables disagree with the supplied {column} setting.')
    prefix = f'{field_name}_'
    feature_rows = []
    for column in master.columns:
        if not isinstance(column, str) or not column.startswith(prefix):
            continue
        roi = column[len(prefix):]
        if not roi.startswith(('lh.', 'rh.')) or roi in ('lh.???', 'rh.???'):
            continue
        hemisphere, code = roi.split('.', 1)
        feature_rows.append({
            'x': column, 'roi_org': roi, 'roi': code, 'hemi': hemisphere.upper(),
            'roi_level': roi_level,
        })
    features = pd.DataFrame(feature_rows, columns=['x', 'roi_org', 'roi', 'hemi', 'roi_level'])
    labels = load_hcp_region_labels(region_labels_path, roi_level=roi_level)
    roi_labels = annotate_hcp_regions(features, labels)
    label_columns = ['x', 'roi_org', 'roi', 'hemi', 'roi_level', 'roi_name']
    roi_labels = roi_labels[label_columns + [column for column in roi_labels
                                            if column not in label_columns]]
    destination = _create_output_dir(qoi_path, output_dir)
    configuration_dir = destination / 'configurations'
    configuration_dir.mkdir()
    summary_rows = []
    for number, (configuration, table) in enumerate(tables.items(), start=1):
        filename = f'configuration_{number:04d}.csv'
        table.assign(roi_level=roi_level, roi_statistic=statistic).to_csv(configuration_dir / filename, index=False)
        counts = table['simulation_match_status'].value_counts()
        summary_rows.append({
            **dict(zip(CONFIGURATION_COLUMNS, configuration)),
            'field_name': field_name,
            'roi_level': roi_level,
            'roi_statistic': statistic,
            **normalization_metadata,
            'total_series': len(table),
            **{status: int(counts.get(status, 0)) for status in MATCH_STATUSES},
            'configuration_table': f'configurations/{filename}',
        })

    level_suffix = '_cortex' if roi_level == 'cortex' else ''
    master_path = destination / f'{field_name}{level_suffix}_clinical_master.csv'
    master.to_csv(master_path, index=False)
    roi_labels.to_csv(destination / 'roi_labels.csv', index=False)
    pd.DataFrame(summary_rows).to_csv(destination / 'match_summary.csv', index=False)
    if unassigned_clinical_series is None:
        unassigned_clinical_series = pd.DataFrame(
            columns=[*SERIES_COLUMNS, 'dataset_assignment_reason'],
        )
    unassigned_clinical_series.to_csv(destination / 'unassigned_clinical_series.csv', index=False)
    extraction_manifest = qoi_path.expanduser().resolve().parent / 'manifest.json'
    extraction_metadata = json.loads(extraction_manifest.read_text()) if extraction_manifest.is_file() else {}
    manifest = {
        'status': 'complete', 'analysis': 'hcp_clinical_master',
        'roi_level': roi_level, 'roi_statistic': statistic,
        'field_name': field_name, **normalization_metadata,
        'qoi_path': str(qoi_path.expanduser().resolve()),
        'clinical_master': str(master_path),
        'roi_statistic_metadata': extraction_metadata.get('roi_statistic_metadata', {}),
        'n_series_rows': len(master), 'n_configurations': len(tables),
    }
    (destination / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return master_path


def main(argv=None):
    args = parse_args(argv)
    # Read the workbook once, then reuse the same clinical inputs for every summary.
    courses     = load_course_data(args.clinical_path.expanduser())
    stimulus    = load_stimulation_data(args.clinical_path.expanduser())
    qoi_path = args.qoi_path.expanduser()
    extraction_root = qoi_path.parent
    if extraction_root.parent.name == 'statistics':
        extraction_root = extraction_root.parent.parent
    if args.output_dir is not None and args.output_dir.expanduser().exists():
        raise FileExistsError(f'Output directory already exists: {args.output_dir}')
    if args.roi_methods is None:
        qoi = read_table(qoi_path)
        inputs = [(resolve_roi_statistic(qoi), qoi_path, qoi)]
    else:
        inputs = []
        for spec in resolve_roi_statistics(args.roi_methods, args.trim_percent, args.percentile):
            identifier = spec['roi_statistic']
            path = statistic_directory(extraction_root, identifier) / qoi_path.name
            qoi = read_table(path)
            if resolve_roi_statistic(qoi) != identifier:
                raise ValueError(f'Extracted QOI statistic differs from the requested method: {path}')
            inputs.append((identifier, path, qoi))
    # Saving mean first preserves its historical directory when multiple methods
    # are requested in any order. Other methods each receive their own directory.
    inputs.sort(key=lambda item: item[0] != 'mean')
    prepared = []
    for identifier, path, qoi in inputs:
        tables = build_clinical_tables(
            courses, stimulus, qoi, field_name=args.field_name,
            normalization_column=args.normalization_column,
            subject_scan_map=(args.subject_scan_map.expanduser()
                              if args.subject_scan_map is not None else None),
        )
        participants = set().union(*dataset_participants(qoi).values())
        unassigned = courses.loc[~courses['person_id'].isin(participants)].copy()
        unassigned['dataset_assignment_reason'] = (
            'Participant is absent from every dataset in the supplied QOI inventory.'
        )
        prepared.append((identifier, path, qoi, tables, unassigned))
    base = None
    for identifier, path, qoi, tables, unassigned in prepared:
        if base is None and identifier != 'mean':
            base = _create_output_dir(extraction_root / qoi_path.name, args.output_dir)
        output = args.output_dir if base is None else statistic_directory(base, identifier)
        master_path = save_clinical_tables(
            tables, qoi_path=path, field_name=args.field_name, output_dir=output,
            unassigned_clinical_series=unassigned,
            roi_level=resolve_roi_level(qoi), roi_statistic=identifier,
            normalization_column=args.normalization_column,
            region_labels_path=args.region_labels,
        )
        if base is None:
            base = master_path.parent
        print(f'Saved {sum(len(table) for table in tables.values())} treatment-series rows '
              f'across {len(tables)} configurations.')
        print(f'ROI level: {resolve_roi_level(qoi)}')
        print(f'ROI statistic: {identifier}')
        print(f'Normalization column: {args.normalization_column or "none"}')
        print(f'Clinical master: {master_path}')
        print(f'ROI labels: {master_path.parent / "roi_labels.csv"}')
        print(f'Match summary: {master_path.parent / "match_summary.csv"}')
        print(f'Unassigned clinical series: {master_path.parent / "unassigned_clinical_series.csv"} '
              f'({len(unassigned)} series)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
