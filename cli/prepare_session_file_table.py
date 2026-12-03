#!/usr/bin/env python3
"""Map each clinical session to one simulation file and write a CSV table."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import tempfile

import pandas as pd

from _bootstrap import configure_imports

configure_imports()

from simnibs_parcel_analysis.utils.prepare_session_file_table import map_session_files


def _pairs(items: list[str], *, repeated: bool = False) -> dict:
    result = {}
    for item in items:
        key, separator, value = item.partition('=')
        key, value = key.strip(), value.strip()
        if not separator or not key or not value or (not repeated and key in result):
            raise ValueError(f'Expected {"a unique " if not repeated else ""}KEY=VALUE, got {item!r}.')
        result[key] = (*result.get(key, ()), value) if repeated else value
    return result


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    result.add_argument('--clinical-file', type=Path, required=True)
    result.add_argument('--session-sheet', default='stimulus')
    result.add_argument('--query-path', '--query', type=Path, default=Path('query_results.csv'),
                        help='Query CSV path; default query_results.csv in the current working directory.')
    result.add_argument('--subject-scan-map', type=Path)
    result.add_argument('--filename', help='Exact basename; works even when the query lacks a filename column.')
    result.add_argument('--file-type', choices=('nifti', 'msh', 'hdf5'))
    result.add_argument('--query-filter', action='append', default=[], metavar='COLUMN=VALUE', help='Exact filter; repeat a column for OR.')
    result.add_argument('--model-type', help='Optional shorthand for query-filter model_type_dir=VALUE.')
    result.add_argument('--simulation-type', choices=('static', 'adaptive'), help='Optional shorthand for step_0 or step_2.')
    result.add_argument('--step', help='Exact step label; arbitrary step_N values supported.')
    result.add_argument('--asf', help='Optional shorthand for query-filter asf=VALUE, e.g. asf_5.')
    result.add_argument('--placement-alias', action='append', default=[], metavar='BT=BL')
    result.add_argument('--allow-unmatched', action='store_true', help='Keep missing matches as blank paths; ambiguity still fails.')
    result.add_argument('--check-files', action='store_true', help='Check matched paths on this computer; default uses cached paths only.')
    result.add_argument('--include-provenance', action='store_true', help='Add matching details; default adds only full_file_path to the session columns.')
    result.add_argument('--output', required=True, help='CSV output path or - for stdout.')
    result.add_argument('--overwrite', action='store_true', help='Atomically replace an existing CSV output.')
    return result


def _write_csv(table: pd.DataFrame, output: str, *, overwrite: bool, protected: set[Path]) -> str:
    if output == '-':
        table.to_csv(sys.stdout, index=False)
        return 'stdout'
    target = Path(output).expanduser().absolute()
    if target.suffix.lower() != '.csv':
        raise ValueError('Output must have a .csv extension, or use - for stdout.')
    if target.resolve() in protected:
        raise ValueError(f'Output would replace an input file: {target}')
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix='.session-files-', dir=target.parent)
    try:
        with os.fdopen(descriptor, 'w', encoding='utf-8', newline='') as handle:
            table.to_csv(handle, index=False)
            handle.flush()
            os.fsync(handle.fileno())
        if overwrite:
            os.replace(temporary, target)
        else:
            os.link(temporary, target)
        return str(target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def run(args: argparse.Namespace) -> Path | str:
    filters = _pairs(args.query_filter, repeated=True)
    step = args.step
    if args.simulation_type:
        selected_step = {'static': 'step_0', 'adaptive': 'step_2'}[args.simulation_type]
        if step is not None and step != selected_step:
            raise ValueError('--step conflicts with --simulation-type.')
        step = selected_step
    for column, value in (('model_type_dir', args.model_type), ('step', step), ('asf', args.asf)):
        if value is not None:
            if column in filters and filters[column] != (value,):
                raise ValueError(f'Shorthand conflicts with --query-filter {column}.')
            filters[column] = (value,)
    mapped = map_session_files(args.clinical_file, args.query_path, session_sheet=args.session_sheet,
                               query_filters=filters, filename=args.filename, file_type=args.file_type,
                               subject_scan_map=args.subject_scan_map, placement_aliases=_pairs(args.placement_alias),
                               allow_unmatched=args.allow_unmatched, check_files=args.check_files,
                               include_provenance=args.include_provenance)
    inputs = [args.clinical_file, args.query_path, *(item for item in (args.subject_scan_map,) if item is not None)]
    protected = {Path(item).expanduser().resolve() for item in inputs}
    protected.update(Path(value).resolve() for value in mapped['full_file_path'].dropna())
    destination = _write_csv(mapped, args.output, overwrite=args.overwrite, protected=protected)
    counts = {'matched': int(mapped['full_file_path'].notna().sum()), 'unmatched': int(mapped['full_file_path'].isna().sum())}
    print(f'Session file table: {destination}; {len(mapped)} rows, {counts}.', file=sys.stderr)
    return destination if destination == 'stdout' else Path(destination)


def main(argv: list[str] | None = None) -> int:
    try:
        run(parser().parse_args(argv))
        return 0
    except (ValueError, OSError, ImportError) as error:
        print(f'ERROR: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
