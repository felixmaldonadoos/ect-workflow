#!/usr/bin/env python3
"""Extract CAB-NP volume parcel statistics from pinned native simulation meshes."""
from __future__ import annotations
import argparse
import re
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _bootstrap import configure_imports
REPO_ROOT = configure_imports()


def parse_args(argv=None):
    atlas_dir = REPO_ROOT / 'atlases/ColeAnticevicNetPartition-master'
    stem = 'CortexSubcortex_ColeAnticevic_NetPartition_wSubcorGSR_parcels_LR'
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--simulation-summary', required=True, type=Path)
    parser.add_argument('--query-path', required=True, type=Path)
    parser.add_argument('--atlas-path', type=Path, default=atlas_dir / (stem + '.dlabel.nii'))
    parser.add_argument('--lut-path', type=Path, default=atlas_dir / (stem + '_LabelKey.txt'))
    parser.add_argument('--field-name', default='magnE_mean')
    parser.add_argument('--roi-methods', nargs='+', choices=('mean', 'trimmean', 'percentile'), default=['mean'],
                        help='Calculate all requested summaries during one pass through each mesh.')
    parser.add_argument('--trim-percent', type=float, default=5,
                        help='Ordinary percentile cutoff at each tail before native-volume-weighted averaging.')
    parser.add_argument('--percentile', type=float, default=95,
                        help='Ordinary unweighted percentile with linear interpolation (default: 95).')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--cache-dir', type=Path)
    parser.add_argument('--chunk-size', type=int, default=100000)
    parser.add_argument('--dry-run', action='store_true', help='Validate atlas and simulation paths without reading field meshes or writing outputs.')
    args = parser.parse_args(argv)
    if args.chunk_size < 1:
        parser.error('--chunk-size must be positive.')
    if re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', args.field_name) is None:
        parser.error('--field-name must be a nonempty field identifier without path separators.')
    from simnibs_parcel_analysis.roi_statistics import resolve_roi_statistics
    try:
        resolve_roi_statistics(args.roi_methods, args.trim_percent, args.percentile)
    except ValueError as error:
        parser.error(str(error))
    return args


def main(argv=None):
    args = parse_args(argv)
    from _volume import load_atlas, run_extraction
    if args.dry_run:
        import pandas as pd
        from _inputs import resolve_simulations
        atlas = load_atlas(args.atlas_path, args.lut_path, args.field_name)
        simulations = resolve_simulations(pd.read_csv(args.simulation_summary, dtype=str, keep_default_na=False), args.query_path)
        for record in simulations.to_dict('records'):
            mesh = Path(record.get('volume_mesh_path', record['full_file_path']))
            m2m = Path(record['m2m_dir'])
            deformation = m2m / 'toMNI/Conform2MNI_nonl.nii.gz'
            if not mesh.is_file():
                raise FileNotFoundError(f'Native whole-head mesh does not exist: {mesh}')
            if not m2m.is_dir() or not deformation.is_file():
                raise FileNotFoundError(f'Matching m2m/nonlinear deformation does not exist: {deformation}')
        from simnibs_parcel_analysis.roi_statistics import resolve_roi_statistics
        statistics = ', '.join(spec['roi_statistic'] for spec in resolve_roi_statistics(
            args.roi_methods, args.trim_percent, args.percentile))
        print(f'CAB-NP preflight: {len(simulations)} pinned simulations; {len(atlas.labels)} volume parcels; '
              f'statistics {statistics}; output {args.output_dir.absolute()}')
        return 0
    destination = run_extraction(
        args.simulation_summary, args.query_path, args.output_dir,
        atlas_path=args.atlas_path, key_path=args.lut_path, field_name=args.field_name,
        cache_dir=args.cache_dir, chunk_size=args.chunk_size,
        roi_methods=args.roi_methods, trim_percent=args.trim_percent, percentile=args.percentile)
    print(f'CAB-NP volume extraction: {destination}')
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, OSError, KeyError, ImportError) as error:
        print(f'CAB-NP extraction: {error}', file=sys.stderr)
        raise SystemExit(1)
