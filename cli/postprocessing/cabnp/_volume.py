"""CAB-NP volume labels sampled at native tetrahedron barycenters."""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
import json
import importlib.metadata
from pathlib import Path
import time
import re
import nibabel as nib
import numpy as np
import pandas as pd

from simnibs_parcel_analysis.roi_statistics import (
    compute_roi_statistic, resolve_roi_statistics, roi_retained_mask, statistic_directory,
)


@dataclass(frozen=True)
class VolumeAtlas:
    labels: pd.DataFrame
    volume: np.ndarray
    affine: np.ndarray
    brainstem_keys: frozenset[int]
    provenance: dict


def digest(path):
    result = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


# Record the implementation actually imported by this process. Later edits of
# the source file must not relabel an already-running process's cache entries.
_IMPLEMENTATION_SHA256 = digest(__file__)


def load_atlas(atlas_path, key_path, field_name='magnE_mean') -> VolumeAtlas:
    """Read the canonical CIFTI and its matched numeric KEYVALUE lookup."""
    if not isinstance(field_name, str) or re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', field_name) is None:
        raise ValueError('field_name must be a nonempty field identifier without path separators.')
    atlas_path, key_path = Path(atlas_path).resolve(), Path(key_path).resolve()
    source_hashes = {str(path): digest(path) for path in (atlas_path, key_path)}
    image = nib.load(str(atlas_path))
    if not isinstance(image, nib.Cifti2Image) or image.ndim != 2 or image.shape[0] != 1:
        raise ValueError('Atlas must be one CIFTI dense-label map, not a 3D atlas or network map.')
    axis, label_axis = image.header.get_axis(1), image.header.get_axis(0)
    if not isinstance(axis, nib.cifti2.BrainModelAxis) or not isinstance(label_axis, nib.cifti2.LabelAxis):
        raise ValueError('Atlas requires CIFTI LabelAxis and BrainModelAxis.')
    key = pd.read_csv(key_path, sep='\t', keep_default_na=False)
    required = {'KEYVALUE', 'LABEL', 'HEMISPHERE', 'NETWORK', 'NETWORKKEY', 'GLASSERLABELNAME'}
    if not required.issubset(key):
        raise ValueError(f'CAB-NP key is missing columns: {sorted(required - set(key))}')
    ids = pd.to_numeric(key['KEYVALUE'], errors='raise')
    if len(key) != 718 or ids.isna().any() or ids.mod(1).ne(0).any() or ids.le(0).any() or ids.duplicated().any():
        raise ValueError('Canonical CAB-NP key must contain 718 unique positive integer KEYVALUE labels.')
    key['KEYVALUE'] = ids.astype(int)
    values = np.asarray(image.dataobj).reshape(-1)
    if not np.isfinite(values).all() or not np.equal(values, np.rint(values)).all():
        raise ValueError('CIFTI atlas must contain finite integer parcel labels.')
    values = values.astype(np.int32)
    declared = label_axis.label[0]
    if set(values) - {0} != set(ids):
        raise ValueError('Atlas parcel keys differ from the matched canonical KEYVALUE lookup.')
    if any(int(row.KEYVALUE) not in declared or declared[int(row.KEYVALUE)][0] != row.LABEL
           for row in key.itertuples(index=False)):
        raise ValueError('CIFTI label names disagree with the KEYVALUE lookup; atlas/key ordering or version differs.')
    surface_ids = set(values[axis.surface_mask]) - {0}
    volume_ids = set(values[axis.volume_mask]) - {0}
    if len(surface_ids) != 360 or len(volume_ids) != 358 or surface_ids & volume_ids:
        raise ValueError('Canonical atlas requires 360 cortical and 358 distinct volumetric parcels.')
    if axis.volume_shape is None or axis.affine is None:
        raise ValueError('CIFTI volume geometry is absent.')
    if not np.isfinite(axis.affine).all() or np.isclose(np.linalg.det(axis.affine[:3, :3]), 0):
        raise ValueError('CIFTI volume affine must be finite and invertible.')
    volume = np.zeros(axis.volume_shape, dtype=np.int32)
    volume[tuple(axis.voxel[axis.volume_mask].T)] = values[axis.volume_mask]
    selected = key.loc[key.KEYVALUE.isin(volume_ids)].copy()
    sides = {'L': 'lh', 'R': 'rh', 'LR': 'lr'}
    if not selected.HEMISPHERE.isin(sides).all():
        raise ValueError('Volume key contains an unsupported hemisphere identity.')
    selected['roi_org'] = [f'{sides[side]}.cabnp_{label}' for side, label in zip(selected.HEMISPHERE, selected.KEYVALUE)]
    labels = pd.DataFrame({
        'x': field_name + '_' + selected.roi_org, 'roi_org': selected.roi_org,
        'roi': selected.KEYVALUE.map(lambda value: f'cabnp_{value}'),
        'roi_name': selected.LABEL, 'HEMISPHERE': selected.HEMISPHERE, 'hemi': selected.HEMISPHERE.map({'L': 'LH', 'R': 'RH', 'LR': 'LR'}),
        'atlas_label': selected.KEYVALUE, 'KEYVALUE': selected.KEYVALUE,
        'network': selected.NETWORK, 'network_id': selected.NETWORKKEY,
        'sampling_domain': 'volume', 'weighting': 'native_tetrahedron_volume',
    }).sort_values('KEYVALUE').reset_index(drop=True)
    brainstem = frozenset(int(row.KEYVALUE) for row in selected.itertuples() if 'Brainstem' in row.LABEL)
    if len(brainstem) != 47:
        raise ValueError('Canonical CAB-NP key must identify 47 brainstem parcels.')
    provenance = {'atlas_path': str(atlas_path), 'atlas_sha256': source_hashes[str(atlas_path)],
                  'key_path': str(key_path), 'key_sha256': source_hashes[str(key_path)],
                  'volume_shape': list(volume.shape), 'volume_affine': np.asarray(axis.affine).tolist(),
                  'n_cortical_labels': 360, 'n_volume_labels': 358}
    if any(digest(path) != expected for path, expected in source_hashes.items()):
        raise ValueError('CAB-NP atlas or key changed while loading; retry with stable inputs.')
    return VolumeAtlas(labels, volume, np.asarray(axis.affine, dtype=float), brainstem, provenance)


def _geometry_digest(mesh):
    result = sha256()
    for raw in (mesh.nodes.node_coord, mesh.elm.node_number_list, mesh.elm.elm_type, mesh.elm.tag1):
        array = np.asarray(raw)
        result.update(str((array.shape, array.dtype.str)).encode())
        result.update(memoryview(np.ascontiguousarray(array)).cast('B'))
    return result.hexdigest()


def _default_deformation(m2m_dir):
    from simnibs.utils.file_finder import SubjectFiles
    return Path(SubjectFiles(subpath=str(m2m_dir)).conf2mni_nonl)


def _label_geometry(mesh, atlas, deformation_path, *, cache_dir, chunk_size,
                    coordinate_transform=None, fingerprints=None):
    """Cache anatomical assignments only; never cache E-field values."""
    fingerprints = {} if fingerprints is None else fingerprints
    deformation_path = Path(deformation_path).resolve(strict=True)
    stat = deformation_path.stat()
    fingerprint_key = (str(deformation_path), stat.st_size, stat.st_mtime_ns)
    if fingerprint_key not in fingerprints:
        fingerprints[fingerprint_key] = digest(deformation_path)
    identity = {'version': 2, 'implementation_sha256': _IMPLEMENTATION_SHA256,
                'geometry_sha256': _geometry_digest(mesh),
                'deformation_path': str(deformation_path), 'deformation_sha256': fingerprints[fingerprint_key],
                'atlas_sha256': atlas.provenance['atlas_sha256'], 'key_sha256': atlas.provenance['key_sha256'],
                'sampling': 'native_GM_WM_tetra_barycenter_to_MNI_nonlinear_then_nearest_atlas_label'}
    cache_key = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    cache_path = None if cache_dir is None else Path(cache_dir) / (cache_key + '.npz')
    if cache_path is not None and cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as cached:
            if json.loads(str(cached['identity'].item())) != identity:
                raise ValueError(f'Prepared label cache identity mismatch: {cache_path}')
            return {name: cached[name].copy() for name in ('indices', 'labels', 'volumes', 'tags', 'outside')}, identity, True
    types, tags = np.asarray(mesh.elm.elm_type), np.asarray(mesh.elm.tag1)
    indices = np.flatnonzero((types == 4) & np.isin(tags, [1, 2]))
    if not len(indices):
        raise ValueError('Native mesh has no GM/WM tetrahedra (element type 4, tags 1/2).')
    image = nib.load(str(deformation_path))
    deformation = (np.asanyarray(image.dataobj), np.asarray(image.affine, dtype=float))
    deformation_data = deformation[0].squeeze()
    if deformation_data.ndim != 4 or deformation_data.shape[-1] != 3:
        raise ValueError('Subject-to-MNI deformation must be a 3-component coordinate volume.')
    inverse_deformation_affine = np.linalg.inv(deformation[1])
    inverse_atlas_affine = np.linalg.inv(atlas.affine)
    if coordinate_transform is None:
        from simnibs.utils.transformations import coordinates_nonlinear
        coordinate_transform = coordinates_nonlinear
    labels = np.zeros(len(indices), dtype=np.int32)
    volumes = np.zeros(len(indices), dtype=np.float64)
    outside = np.zeros(len(indices), dtype=bool)
    coordinates, connectivity = np.asarray(mesh.nodes.node_coord, dtype=float), np.asarray(mesh.elm.node_number_list)
    for start in range(0, len(indices), chunk_size):
        stop = min(start + chunk_size, len(indices))
        chunk_connectivity = connectivity[indices[start:stop], :4]
        if (chunk_connectivity < 1).any() or (chunk_connectivity > len(coordinates)).any():
            raise ValueError('Tetrahedron connectivity contains invalid one-based node indices.')
        vertices = coordinates[chunk_connectivity - 1]
        if not np.isfinite(vertices).all():
            raise ValueError('Native tetrahedron coordinates must be finite.')
        centers, edges = vertices.mean(axis=1), vertices[:, 1:] - vertices[:, :1]
        weights = np.abs(np.einsum('ij,ij->i', np.cross(edges[:, 0], edges[:, 1]), edges[:, 2])) / 6
        if not np.isfinite(weights).all() or np.any(weights <= 0):
            raise ValueError('GM/WM tetrahedra must have finite positive native volume.')
        volumes[start:stop] = weights
        voxel = centers @ inverse_deformation_affine[:3, :3].T + inverse_deformation_affine[:3, 3]
        inside = ((voxel >= 0) & (voxel <= np.asarray(deformation_data.shape[:3]) - 1)).all(axis=1)
        chunk_labels = np.zeros(stop - start, dtype=np.int32)
        if inside.any():
            mapped = np.asarray(coordinate_transform(centers[inside], deformation), dtype=float)
            if mapped.shape != (int(inside.sum()), 3) or not np.isfinite(mapped).all():
                raise ValueError('Nonlinear coordinate transform returned invalid MNI coordinates.')
            atlas_voxel = np.rint(mapped @ inverse_atlas_affine[:3, :3].T + inverse_atlas_affine[:3, 3]).astype(np.int64)
            in_atlas = ((atlas_voxel >= 0) & (atlas_voxel < np.asarray(atlas.volume.shape))).all(axis=1)
            assigned = np.zeros(len(mapped), dtype=np.int32)
            assigned[in_atlas] = atlas.volume[tuple(atlas_voxel[in_atlas].T)]
            chunk_labels[inside] = assigned
        labels[start:stop], outside[start:stop] = chunk_labels, ~inside
    if outside.all():
        raise ValueError('All GM/WM tetrahedra are outside the deformation grid; check anatomical alignment.')
    result = {'indices': indices, 'labels': labels, 'volumes': volumes, 'tags': tags[indices], 'outside': outside}
    if cache_path is not None:
        import os
        import tempfile
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(prefix='.cabnp-labels-', dir=cache_path.parent)
        try:
            with os.fdopen(descriptor, 'wb') as stream:
                np.savez_compressed(stream, **result, identity=np.array(json.dumps(identity, sort_keys=True)))
            Path(temporary).replace(cache_path)
        finally:
            Path(temporary).unlink(missing_ok=True)
    return result, identity, False


def extract_volume_values(mesh_path, m2m_dir, atlas, *, field_name='magnE_mean',
                          cache_dir=None, chunk_size=100000, mesh_loader=None,
                          coordinate_transform=None, deformation_path=None, fingerprints=None):
    """Compatibility API returning the native-volume-weighted parcel means."""
    values, audits, metadata = extract_volume_statistics(
        mesh_path, m2m_dir, atlas, field_name=field_name, cache_dir=cache_dir,
        chunk_size=chunk_size, mesh_loader=mesh_loader, coordinate_transform=coordinate_transform,
        deformation_path=deformation_path, fingerprints=fingerprints)
    return values['mean'], audits['mean'], metadata


def extract_volume_statistics(mesh_path, m2m_dir, atlas, *, field_name='magnE_mean',
                              cache_dir=None, chunk_size=100000, mesh_loader=None,
                              coordinate_transform=None, deformation_path=None, fingerprints=None,
                              roi_methods=('mean',), trim_percent=5, percentile=95):
    """Load/map one native mesh once and calculate all requested ROI summaries."""
    specs = resolve_roi_statistics(roi_methods, trim_percent, percentile)
    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size < 1:
        raise ValueError('chunk_size must be a positive integer.')
    if mesh_loader is None:
        from simnibs import read_msh
        mesh_loader = read_msh
    started = time.monotonic()
    mesh_file = Path(mesh_path)
    before = mesh_file.stat() if mesh_file.is_file() else None
    mesh = mesh_loader(str(mesh_path))
    fields = [item for item in mesh.elmdata if item.field_name == field_name]
    if len(fields) != 1 or any(item.field_name == field_name for item in mesh.nodedata):
        raise ValueError(f'{mesh_path}: {field_name!r} requires exactly one scalar ElementData field and no matching NodeData.')
    source = np.asarray(fields[0].value)
    if np.iscomplexobj(source):
        raise ValueError('Native E-field must contain real scalar ElementData.')
    if source.ndim == 2 and source.shape[1] == 1:
        source = source[:, 0]
    if source.shape != (int(mesh.elm.nr),):
        raise ValueError('Native E-field must have one scalar value per element; vector fields are unsupported.')
    values = source.astype(float, copy=False)
    mesh.elmdata, mesh.nodedata = [], []
    del fields, source
    prepared, identity, reused = _label_geometry(
        mesh, atlas, deformation_path or _default_deformation(m2m_dir),
        cache_dir=cache_dir, chunk_size=chunk_size,
        coordinate_transform=coordinate_transform, fingerprints=fingerprints)
    sampled = values[prepared['indices']]
    statistics = {spec['roi_statistic']: {} for spec in specs}
    diagnostics = {spec['roi_statistic']: [] for spec in specs}
    finite = np.isfinite(sampled)
    for row in atlas.labels.itertuples(index=False):
        parcel = prepared['labels'] == int(row.KEYVALUE)
        # Prepared geometry already contains only brain tetrahedra, tags WM=1/GM=2.
        # Every CAB-NP volume parcel uses both model tissue classes.
        eligible = parcel
        valid = eligible & finite
        parcel_values, parcel_weights = sampled[valid], prepared['volumes'][valid]
        count = len(parcel_values)
        for spec in specs:
            identifier, method = spec['roi_statistic'], spec['method']
            value = compute_roi_statistic(parcel_values, method=method, weights=parcel_weights,
                                          trim_percent=trim_percent, percentile=percentile)
            retained = roi_retained_mask(parcel_values, method=method, weights=parcel_weights,
                                         trim_percent=trim_percent, percentile=percentile)
            n_retained = int(retained.sum())
            status = ('missing_atlas_support' if not parcel.any() else 'no_finite_field') if not count else (
                'ok' if n_retained else 'empty_after_trimming')
            statistics[identifier][row.roi_org] = value
            diagnostic = {
                'roi_org': row.roi_org, 'KEYVALUE': int(row.KEYVALUE), 'sampling_domain': 'volume',
                'roi_statistic': identifier, 'status': status, 'value_E': value,
                'negative_statistic': bool(n_retained and value < 0),
                'n_atlas_elements': int(parcel.sum()), 'n_included_tissue': int(eligible.sum()),
                'n_valid': count, 'n_retained': n_retained, 'n_trimmed': count - n_retained,
                'n_nonfinite': int((eligible & ~finite).sum()),
                'n_negative': int((parcel_values[retained] < 0).sum()),
                'weight_mm3': float(parcel_weights[retained].sum()),
                'min_field': float(parcel_values[retained].min()) if n_retained else float('nan'),
            }
            if method == 'mean':
                diagnostic.update(mean_E=value, negative_mean=bool(n_retained and value < 0))
            diagnostics[identifier].append(diagnostic)
    volume_mean = float(np.average(sampled[finite], weights=prepared['volumes'][finite])) if finite.any() else float('nan')
    if finite.any() and not np.isfinite(volume_mean):
        raise ValueError('Native GM/WM volume-weighted global mean overflowed.')
    metadata = {'geometry': identity, 'cache_reused': reused, 'n_brain_tetrahedra': len(sampled),
                'n_outside_deformation': int(prepared['outside'].sum()), 'n_nonfinite': int((~finite).sum()),
                'n_negative': int((finite & (sampled < 0)).sum()), 'volume_mean': volume_mean,
                'elapsed_seconds': time.monotonic() - started}
    if before is not None:
        after = mesh_file.stat()
        attributes = ('st_size', 'st_mtime_ns', 'st_ino', 'st_dev')
        if any(getattr(before, name) != getattr(after, name) for name in attributes):
            raise ValueError(f'Native mesh changed during extraction: {mesh_file}')
        metadata.update(mesh_size_bytes=before.st_size, mesh_mtime_ns=before.st_mtime_ns)
    return statistics, diagnostics, metadata


def run_extraction(simulation_summary, query_path, output_dir, *, atlas_path, key_path,
                   field_name='magnE_mean', cache_dir=None, chunk_size=100000,
                   mesh_loader=None, coordinate_transform=None,
                   roi_methods=('mean',), trim_percent=5, percentile=95) -> Path:
    """Resolve pinned simulations and write an independently consumable QOI run."""
    from _inputs import resolve_simulations
    specs = resolve_roi_statistics(roi_methods, trim_percent, percentile)
    summary_path, query_path = Path(simulation_summary).resolve(), Path(query_path).resolve()
    input_hashes = {str(path): digest(path) for path in (summary_path, query_path)}
    simulations = resolve_simulations(pd.read_csv(summary_path, dtype=str, keep_default_na=False), query_path)
    if simulations.empty:
        raise ValueError('No pinned matched simulations remain for CAB-NP volume extraction.')
    atlas = load_atlas(atlas_path, key_path, field_name)
    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=False)
    prepared_dir = Path(cache_dir).expanduser().resolve() if cache_dir is not None else destination / 'prepared_labels'
    rows = {spec['roi_statistic']: [] for spec in specs}
    diagnostics = {spec['roi_statistic']: [] for spec in specs}
    metadata, extractions, fingerprints = [], {}, {}
    for record in simulations.to_dict('records'):
        mesh_path = record.get('volume_mesh_path', record['full_file_path'])
        key = (str(mesh_path), str(record['m2m_dir']))
        if key not in extractions:
            print(f"Extracting CAB-NP volume parcels: {record['simulation_id']}", flush=True)
            extractions[key] = extract_volume_statistics(
                mesh_path, record['m2m_dir'], atlas, field_name=field_name,
                cache_dir=prepared_dir, chunk_size=chunk_size, mesh_loader=mesh_loader,
                coordinate_transform=coordinate_transform, fingerprints=fingerprints,
                roi_methods=roi_methods, trim_percent=trim_percent, percentile=percentile)
        statistics, audits, details = extractions[key]
        for spec in specs:
            identifier = spec['roi_statistic']
            raw, audit = statistics[identifier], audits[identifier]
            if set(raw) & set(record):
                raise ValueError('Query metadata conflicts with generated CAB-NP ROI names.')
            rows[identifier].append({**record, **raw, 'volume_mean': details['volume_mean'],
                                     'roi_level': 'parcel', 'roi_statistic': identifier, 'atlas': 'cabnp_volume'})
            diagnostics[identifier].extend({'simulation_id': record['simulation_id'], **item} for item in audit)
        mesh_file = Path(mesh_path)
        stat = mesh_file.stat() if mesh_file.is_file() else None
        metadata.append({'simulation_id': record['simulation_id'], 'mesh_path': str(mesh_path),
                         'mesh_size_bytes': None if stat is None else stat.st_size,
                         'mesh_mtime_ns': None if stat is None else stat.st_mtime_ns, **details})
    manifest_common = {
        'status': 'complete', 'analysis': 'cabnp_volume_extraction', 'atlas': 'cabnp_volume',
        'roi_level': 'parcel', 'field_name': field_name,
        'simulation_summary': str(summary_path), 'simulation_summary_sha256': input_hashes[str(summary_path)],
        'query_path': str(query_path), 'query_sha256': input_hashes[str(query_path)],
        'atlas_provenance': atlas.provenance, 'n_simulations': len(simulations), 'n_roi_columns': len(atlas.labels),
        'n_unique_meshes': len(extractions), 'chunk_size': chunk_size,
        'tissue_policy': 'WM tag 1 and GM tag 2 for every CAB-NP volume parcel; exclude other model tissues',
        'field_scaling': 'none',
        'zero_policy': 'retain', 'nonfinite_policy': 'exclude with diagnostics',
        'negative_policy': 'retain signed finite values without clipping; diagnose negative means before modeling',
        'volume_mean_domain': 'all finite native GM/WM tetrahedra, independent of atlas coverage',
        'numpy_version': np.__version__, 'pandas_version': pd.__version__,
        'nibabel_version': nib.__version__, 'simnibs_version': importlib.metadata.version('simnibs'),
        'simulations': metadata,
    }
    for item in metadata:
        if not np.isfinite(item['volume_mean']):
            item['volume_mean'] = None
    if any(digest(path) != expected for path, expected in input_hashes.items()):
        raise ValueError('Input summary/query changed during extraction; no completion manifest was written.')
    for name in ('atlas', 'key'):
        provenance = atlas.provenance
        if digest(provenance[f'{name}_path']) != provenance[f'{name}_sha256']:
            raise ValueError('CAB-NP atlas or key changed during extraction; no completion manifest was written.')
    for spec in specs:
        identifier, method = spec['roi_statistic'], spec['method']
        directory = statistic_directory(destination, identifier)
        if directory != destination:
            directory.mkdir(parents=True, exist_ok=False)
        qoi = directory / f'{field_name}_all.csv'
        pd.DataFrame(rows[identifier]).to_csv(qoi, index=False, na_rep='NaN')
        labels = atlas.labels.assign(
            roi_statistic=identifier,
            weighting='ordinary_unweighted_percentile' if method == 'percentile' else 'native_tetrahedron_volume')
        labels.to_csv(directory / 'roi_labels.csv', index=False, na_rep='NaN')
        pd.DataFrame(diagnostics[identifier]).to_csv(directory / 'roi_summary_diagnostics.csv', index=False, na_rep='NaN')
        weighting = ('none; ordinary unweighted percentile' if method == 'percentile'
                     else 'native tetrahedron volume in mm3')
        statistic_metadata = {
            **spec, 'domain': 'finite native GM/WM tetrahedral barycenter samples within each volume parcel',
            'quantile_method': 'linear',
            'selection': ('inclusive ordinary percentile cutoffs' if method == 'trimmean' else 'all finite ROI samples'),
            'aggregation': 'ordinary unweighted percentile' if method == 'percentile' else 'native-volume-weighted mean',
            'n_empty_after_trimming': sum(item['status'] == 'empty_after_trimming' for item in diagnostics[identifier]),
        }
        manifest = {
            **manifest_common, 'roi_statistic': identifier, 'roi_statistic_metadata': statistic_metadata,
            'weighting': weighting,
            'results': {'qoi': qoi.name, 'roi_labels': 'roi_labels.csv', 'diagnostics': 'roi_summary_diagnostics.csv'},
            'output_sha256': {path.name: digest(path) for path in (
                qoi, directory / 'roi_labels.csv', directory / 'roi_summary_diagnostics.csv')},
        }
        if any(digest(path) != expected for path, expected in input_hashes.items()):
            raise ValueError('Input summary/query changed during extraction; no completion manifest was written.')
        if any(digest(atlas.provenance[f'{name}_path']) != atlas.provenance[f'{name}_sha256']
               for name in ('atlas', 'key')):
            raise ValueError('CAB-NP atlas or key changed during extraction; no completion manifest was written.')
        (directory / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    return destination
