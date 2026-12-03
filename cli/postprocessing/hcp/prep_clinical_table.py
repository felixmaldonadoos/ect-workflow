#!/usr/bin/env python3
"""Attach extracted HCP ROI values to clinical treatment-series information."""

from __future__ import annotations

import argparse
from datetime import datetime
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
                        help='Extracted ROI CSV produced by analysis.py.')
    parser.add_argument('--clinical-path', type=Path, required=True,
                        help='CGI workbook containing Sheet1 and stimulus.')
    parser.add_argument('--field-name', default='magnE_mean',
                        help='Original mesh field name, preserved in ROI column names.')
    parser.add_argument('--subject-scan-map', type=Path,
                        help='Optional JSON mapping of person IDs to modeled scan IDs.')
    parser.add_argument('--output-dir', type=Path,
                        help='New output directory; existing directories are never overwritten.')
    args = parser.parse_args(argv)
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', args.field_name):
        parser.error('--field-name must be a nonempty field identifier without path separators.')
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
):
    """Save one validated run without replacing previous output files."""
    if not tables:
        raise ValueError('No clinical configuration tables to save.')

    master = pd.concat(tables.values(), ignore_index=True)
    destination = _create_output_dir(qoi_path, output_dir)
    configuration_dir = destination / 'configurations'
    configuration_dir.mkdir()
    summary_rows = []
    for number, (configuration, table) in enumerate(tables.items(), start=1):
        filename = f'configuration_{number:04d}.csv'
        table.to_csv(configuration_dir / filename, index=False)
        counts = table['simulation_match_status'].value_counts()
        summary_rows.append({
            **dict(zip(CONFIGURATION_COLUMNS, configuration)),
            'field_name': field_name,
            'total_series': len(table),
            **{status: int(counts.get(status, 0)) for status in MATCH_STATUSES},
            'configuration_table': f'configurations/{filename}',
        })

    master_path = destination / f'{field_name}_clinical_master.csv'
    master.to_csv(master_path, index=False)
    pd.DataFrame(summary_rows).to_csv(destination / 'match_summary.csv', index=False)
    if unassigned_clinical_series is None:
        unassigned_clinical_series = pd.DataFrame(
            columns=[*SERIES_COLUMNS, 'dataset_assignment_reason'],
        )
    unassigned_clinical_series.to_csv(destination / 'unassigned_clinical_series.csv', index=False)
    return master_path


def main(argv=None):
    args = parse_args(argv)
    # Each static sheet and the extracted inventory are read once per run.
    courses = load_course_data(args.clinical_path.expanduser())
    stimulus = load_stimulation_data(args.clinical_path.expanduser())
    qoi = read_table(args.qoi_path.expanduser())
    tables = build_clinical_tables(
        courses, stimulus, qoi,
        field_name=args.field_name,
        subject_scan_map=(args.subject_scan_map.expanduser()
                          if args.subject_scan_map is not None else None),
    )
    participants = set().union(*dataset_participants(qoi).values())
    unassigned_clinical_series = courses.loc[
        ~courses['person_id'].isin(participants)
    ].copy()
    unassigned_clinical_series['dataset_assignment_reason'] = (
        'Participant is absent from every dataset in the supplied QOI inventory.'
    )
    master_path = save_clinical_tables(
        tables, qoi_path=args.qoi_path, field_name=args.field_name,
        output_dir=args.output_dir,
        unassigned_clinical_series=unassigned_clinical_series,
    )

    print(f'Saved {sum(len(table) for table in tables.values())} treatment-series rows '
          f'across {len(tables)} configurations.')
    print(f'Clinical master: {master_path}')
    print(f'Match summary: {master_path.parent / "match_summary.csv"}')
    print(f'Unassigned clinical series: {master_path.parent / "unassigned_clinical_series.csv"} '
          f'({len(unassigned_clinical_series)} series)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
