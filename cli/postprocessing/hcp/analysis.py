import argparse
import os
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path
import time

import numpy as np
import pandas as pd
import simnibs


def _init_worker(atlas, field_name):
    global _worker_atlas, _worker_field_name
    _worker_atlas = atlas
    _worker_field_name = field_name


def _extract_roi_fields_worker(mesh_file):
    return extract_roi_fields(
        mesh_file, field_name=_worker_field_name, atlas=_worker_atlas
    )


def extract_roi_fields(mesh_file, field_name="magnE_mean", atlas=None):
    """Return a 1 x N table of area-weighted HCP_MMP1 means from an fsaverage mesh."""
    mesh = simnibs.read_msh(mesh_file)
    field = mesh.field[field_name].value
    node_areas = mesh.nodes_areas().value
    if atlas is None:
        atlas = simnibs.get_atlas("HCP_MMP1", hemi="both")

    roi_means = {
        roi_name: np.average(field[roi], weights=node_areas[roi])
        for roi_name, roi in atlas.items()
    }
    return pd.DataFrame([roi_means])


def save_results(df_results, field_name, results_root='/projects/p32903/Alex2/results'):
    """Save results in a unique dated directory and return the CSV path."""
    base_results_dir = os.path.join(results_root, 'hcp', f'hcp_{datetime.now():%Y%m%d}')
    results_dir = base_results_dir
    suffix = 1
    while True:
        try:
            os.makedirs(results_dir)
            break
        except FileExistsError:
            results_dir = f'{base_results_dir}_{suffix}'
            suffix += 1
    fn_out = os.path.join(results_dir, f'{field_name}_all.csv')
    df_results.to_csv(fn_out, index=False)
    return fn_out


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Extract area-weighted HCP ROI means for every mesh in a query CSV.'
    )
    parser.add_argument('--field-name', default='magnE_mean', help='Mesh field to analyze')
    parser.add_argument('--cpus', type=int, default=1, help='Number of worker processes')
    parser.add_argument(
        '--query-path', type=Path, default=Path(__file__).resolve().with_name('sample.csv'),
        help='Query CSV containing full_file_path',
    )
    parser.add_argument(
        '--results-root', type=Path, default=Path('/projects/p32903/Alex2/results'),
        help='Parent directory for dated result directories',
    )
    args = parser.parse_args(argv)
    if args.cpus < 1:
        parser.error('--cpus must be a positive integer')
    if not args.field_name.strip():
        parser.error('--field-name must not be empty')
    field_name = args.field_name

    df_query = pd.read_csv(args.query_path)
    mesh_files = df_query.full_file_path.values
    if len(mesh_files) == 0:
        raise ValueError('No mesh files available for analysis')

    worker_count = min(args.cpus, len(mesh_files))
    print(
        f'Processing {len(mesh_files)} mesh files for {field_name} '
        f'with {worker_count} worker(s)',
        flush=True,
    )

    t0 = time.perf_counter()
    atlas = simnibs.get_atlas("HCP_MMP1", hemi="both")
    if worker_count == 1:
        rows = [
            extract_roi_fields(mesh_file, field_name=field_name, atlas=atlas)
            for mesh_file in mesh_files
        ]
    else:
        with Pool(
            processes=worker_count,
            initializer=_init_worker,
            initargs=(atlas, field_name),
        ) as pool:
            rows = pool.map(_extract_roi_fields_worker, mesh_files, chunksize=1)
    roi_fields = pd.concat(rows, ignore_index=True)
    roi_fields.index = df_query.index
    df_results = pd.concat([df_query, roi_fields], axis=1)

    fn_out = save_results(df_results, field_name, results_root=args.results_root)
    te = time.perf_counter() - t0
    print(f'elapsed time: {te:0.2f} s (N = {len(mesh_files)} files; {te/len(mesh_files):0.2f} s/file)')
    print(f'Saved results to {fn_out}')


if __name__ == "__main__":
    main()
