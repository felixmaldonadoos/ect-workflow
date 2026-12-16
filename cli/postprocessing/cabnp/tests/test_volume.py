"""Independent small native-tetrahedron contracts for CAB-NP extraction."""
from copy import deepcopy
import csv
from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _volume
from _volume import VolumeAtlas, extract_volume_values, load_atlas


def make_mesh(values, tags=None, centers=None, scales=None):
    count = len(values)
    centers = np.array(centers if centers is not None else [[1., 1., 1.]] * count)
    scales = np.array(scales if scales is not None else [1.] * count)
    unit = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]) - .25
    vertices = centers[:, None] + scales[:, None, None] * unit
    return SimpleNamespace(
        nodes=SimpleNamespace(node_coord=vertices.reshape(-1, 3)),
        elm=SimpleNamespace(nr=count, node_number_list=np.arange(1, 4 * count + 1).reshape(-1, 4),
                            elm_type=np.full(count, 4), tag1=np.array(tags if tags is not None else [2] * count)),
        elmdata=[SimpleNamespace(field_name='magnE_mean', value=np.asarray(values, dtype=float))], nodedata=[])


@pytest.fixture
def atlas():
    labels = pd.DataFrame({'KEYVALUE': [1010, 1050, 1060, 1070],
                           'roi_org': ['lh.cabnp_1010', 'lr.cabnp_1050', 'rh.cabnp_1060', 'lh.cabnp_1070']})
    data = np.zeros((10, 10, 10), dtype=np.int32)
    data[1, 1, 1], data[3, 1, 1], data[5, 1, 1] = 1010, 1050, 1070
    return VolumeAtlas(labels, data, np.eye(4), frozenset([1050]),
                       {'atlas_sha256': 'fixture-atlas', 'key_sha256': 'fixture-key'})


@pytest.fixture
def deformation(tmp_path):
    path = tmp_path / 'Conform2MNI_nonl.nii.gz'
    data = np.moveaxis(np.indices((10, 10, 10), dtype=np.float32), 0, -1)
    nib.save(nib.Nifti1Image(data, np.eye(4)), path)
    return path


def extract(mesh, atlas, deformation, **kwargs):
    return extract_volume_values('synthetic.msh', '.', atlas, mesh_loader=lambda path: deepcopy(mesh),
                                 deformation_path=deformation,
                                 coordinate_transform=kwargs.pop('coordinate_transform', lambda points, warp: points), **kwargs)


def test_native_volume_weights_and_true_zero(atlas, deformation):
    mesh = make_mesh([0., 9.], scales=[1., 2.])
    values, audit, metadata = extract(mesh, atlas, deformation, chunk_size=1)
    assert values['lh.cabnp_1010'] == pytest.approx(8.)
    assert values['lh.cabnp_1010'] != np.mean([0., 9.])
    assert audit[0]['n_valid'] == 2
    assert audit[0]['weight_mm3'] == pytest.approx(9 / 6)
    assert metadata['volume_mean'] == pytest.approx(8.)


def test_tissue_policy_signed_values_nonfinite_and_empty_labels(atlas, deformation):
    mesh = make_mesh([2., 100., -4., 8., np.nan, np.inf], tags=[2, 1, 1, 2, 2, 2],
                     centers=[[1, 1, 1], [1, 1, 1], [3, 1, 1], [3, 1, 1], [5, 1, 1], [5, 1, 1]],
                     scales=[1., 2., 1., 1., 1., 1.])
    values, audit, metadata = extract(mesh, atlas, deformation)
    by_key = {row['KEYVALUE']: row for row in audit}
    # Ordinary and brainstem parcels both include WM and GM using native volume weights.
    assert values['lh.cabnp_1010'] == pytest.approx((2. + 8 * 100.) / 9)
    assert by_key[1010]['n_valid'] == by_key[1010]['n_included_tissue'] == 2
    assert values['lr.cabnp_1050'] == 2.
    assert by_key[1050]['n_negative'] == 1
    assert by_key[1050]['min_field'] == -4.
    assert np.isnan(values['rh.cabnp_1060']) and by_key[1060]['status'] == 'missing_atlas_support'
    assert np.isnan(values['lh.cabnp_1070']) and by_key[1070]['status'] == 'no_finite_field'
    assert by_key[1070]['n_nonfinite'] == 2
    assert metadata['n_negative'] == 1


def test_negative_parcel_mean_is_preserved_without_clipping(atlas, deformation):
    values, audit, _ = extract(make_mesh([-3.]), atlas, deformation)
    assert values['lh.cabnp_1010'] == -3.
    assert audit[0]['n_negative'] == 1


def test_wm_only_ordinary_parcel_is_valid_and_absent_parcel_stays_missing(atlas, deformation):
    values, audit, _ = extract(make_mesh([100.], tags=[1]), atlas, deformation)
    assert values['lh.cabnp_1010'] == pytest.approx(100.)
    assert audit[0]['status'] == 'ok' and audit[0]['n_valid'] == 1
    assert np.isnan(values['lr.cabnp_1050']) and audit[1]['status'] == 'missing_atlas_support'


def test_outside_deformation_is_not_clamped_and_chunks_are_bounded(atlas, deformation):
    calls = []
    def transform(points, warp):
        calls.append(points.copy())
        return points
    mesh = make_mesh([5., 100., 5.], centers=[[1, 1, 1], [20, 1, 1], [1, 1, 1]])
    values, _, metadata = extract(mesh, atlas, deformation, chunk_size=1, coordinate_transform=transform)
    assert values['lh.cabnp_1010'] == 5.
    assert metadata['n_outside_deformation'] == 1
    assert len(calls) == 2 and all(len(points) == 1 for points in calls)
    with pytest.raises(ValueError, match='All GM/WM tetrahedra'):
        extract(make_mesh([1.], centers=[[20, 1, 1]]), atlas, deformation)


def test_physical_affines_control_atlas_lookup(atlas, deformation):
    affine = np.eye(4)
    affine[0, 3] = -2  # world x=1 corresponds to atlas voxel x=3 (brainstem).
    shifted = replace(atlas, affine=affine)
    values, _, _ = extract(make_mesh([7.], tags=[1]), shifted, deformation)
    assert values['lr.cabnp_1050'] == pytest.approx(7.)
    assert np.isnan(values['lh.cabnp_1010'])


def test_cache_reuses_geometry_but_not_field_and_invalidates_inputs(atlas, deformation, tmp_path):
    calls = []
    def transform(points, warp):
        calls.append(1)
        return points
    cache = tmp_path / 'cache'
    first = make_mesh([1.])
    _, _, metadata = extract(first, atlas, deformation, cache_dir=cache, coordinate_transform=transform)
    assert not metadata['cache_reused'] and len(calls) == 1
    values, _, metadata = extract(make_mesh([9.]), atlas, deformation, cache_dir=cache, coordinate_transform=transform)
    assert metadata['cache_reused'] and len(calls) == 1 and values['lh.cabnp_1010'] == 9.
    changed = make_mesh([1.], scales=[1.1])
    _, _, metadata = extract(changed, atlas, deformation, cache_dir=cache, coordinate_transform=transform)
    assert not metadata['cache_reused'] and len(calls) == 2
    changed_atlas = replace(atlas, provenance={**atlas.provenance, 'atlas_sha256': 'different'})
    _, _, metadata = extract(first, changed_atlas, deformation, cache_dir=cache, coordinate_transform=transform)
    assert not metadata['cache_reused'] and len(calls) == 3
    image = nib.load(deformation)
    nib.save(nib.Nifti1Image(np.asanyarray(image.dataobj) + .01, image.affine), deformation)
    _, _, metadata = extract(first, atlas, deformation, cache_dir=cache, coordinate_transform=transform)
    assert not metadata['cache_reused'] and len(calls) == 4


@pytest.mark.parametrize('kind', ['vector', 'node', 'duplicate', 'missing', 'complex', 'degenerate'])
def test_invalid_native_inputs_fail(atlas, deformation, kind):
    mesh = make_mesh([1.])
    if kind == 'vector':
        mesh.elmdata[0].value = np.ones((1, 3))
    elif kind == 'node':
        mesh.nodedata.append(mesh.elmdata[0])
    elif kind == 'duplicate':
        mesh.elmdata.append(mesh.elmdata[0])
    elif kind == 'missing':
        mesh.elmdata = []
    elif kind == 'complex':
        mesh.elmdata[0].value = np.array([1j])
    elif kind == 'degenerate':
        mesh.nodes.node_coord[:] = 0
    with pytest.raises(ValueError):
        extract(mesh, atlas, deformation)


def test_bundled_canonical_atlas_uses_actual_keys_and_separates_volume():
    root = Path(__file__).resolve().parents[4]
    atlas_dir = root / 'atlases/ColeAnticevicNetPartition-master'
    stem = 'CortexSubcortex_ColeAnticevic_NetPartition_wSubcorGSR_parcels_LR'
    atlas_path, key_path = atlas_dir / (stem + '.dlabel.nii'), atlas_dir / (stem + '_LabelKey.txt')
    if not atlas_path.is_file():
        pytest.skip('Optional local CAB-NP distribution is not installed.')
    atlas = load_atlas(atlas_path, key_path)
    assert len(atlas.labels) == 358
    assert len(atlas.brainstem_keys) == 47
    assert atlas.labels.HEMISPHERE.isin(['L', 'R', 'LR']).all()
    assert atlas.labels.KEYVALUE.min() == 1010
    assert 'lr.cabnp_' in ' '.join(atlas.labels.roi_org)
    assert (atlas.labels.x == 'magnE_mean_' + atlas.labels.roi_org).all()
    assert atlas.volume.shape == (91, 109, 91)


@pytest.mark.parametrize('change_source', [None, 'atlas', 'key'])
def test_run_outputs_preserve_simulation_rows_and_completion_manifest(atlas, deformation, tmp_path, monkeypatch, change_source):
    import json
    summary, query = tmp_path / 'summary.csv', tmp_path / 'query.csv'
    summary.write_text('simulation_id\na\n')
    query.write_text('full_file_path\nplaceholder\n')
    atlas_source, key_source = tmp_path / 'source_atlas.dlabel.nii', tmp_path / 'source_key.tsv'
    atlas_source.write_text('fixed atlas')
    key_source.write_text('fixed key')
    atlas = replace(atlas, provenance={'atlas_path': str(atlas_source), 'atlas_sha256': _volume.digest(atlas_source),
                                       'key_path': str(key_source), 'key_sha256': _volume.digest(key_source)})
    mesh_path = tmp_path / 'native.msh'
    mesh_path.touch()
    simulations = pd.DataFrame([
        {'simulation_id': 'a', 'full_file_path': str(mesh_path), 'm2m_dir': str(tmp_path), 'asf': 'asf_5'},
        {'simulation_id': 'b', 'full_file_path': str(mesh_path), 'm2m_dir': str(tmp_path), 'asf': 'asf_5'},
    ])
    monkeypatch.setitem(sys.modules, '_inputs', SimpleNamespace(resolve_simulations=lambda summary, query: simulations))
    monkeypatch.setattr(_volume, 'load_atlas', lambda *args: atlas)
    monkeypatch.setattr(_volume, '_default_deformation', lambda path: deformation)
    reads = []
    def loader(path):
        reads.append(path)
        if change_source is not None:
            {'atlas': atlas_source, 'key': key_source}[change_source].write_text('changed during extraction')
        return make_mesh([0., 9.], scales=[1., 2.])
    if change_source is not None:
        with pytest.raises(ValueError, match='atlas or key changed during extraction'):
            _volume.run_extraction(summary, query, tmp_path / 'output', atlas_path='atlas', key_path='key',
                                   mesh_loader=loader, coordinate_transform=lambda points, warp: points)
        assert not (tmp_path / 'output/manifest.json').exists()
        return
    output = _volume.run_extraction(summary, query, tmp_path / 'output', atlas_path='atlas', key_path='key',
                                     mesh_loader=loader, coordinate_transform=lambda points, warp: points)
    qoi = pd.read_csv(output / 'magnE_mean_all.csv')
    assert qoi.simulation_id.tolist() == ['a', 'b']
    assert qoi['lh.cabnp_1010'].tolist() == [8., 8.]
    assert qoi.full_file_path.tolist() == [str(mesh_path)] * 2
    assert 'brain_mean' not in qoi
    assert len(reads) == 1
    manifest = json.loads((output / 'manifest.json').read_text())
    assert manifest['status'] == 'complete' and manifest['n_unique_meshes'] == 1
    assert set(manifest['output_sha256']) == {'magnE_mean_all.csv', 'roi_labels.csv', 'roi_summary_diagnostics.csv'}
    for filename, checksum in manifest['output_sha256'].items():
        assert checksum == _volume.digest(output / filename)
    assert len(pd.read_csv(output / 'roi_summary_diagnostics.csv')) == 8
    with (output / 'magnE_mean_all.csv').open(newline='') as stream:
        saved = next(csv.DictReader(stream))
    assert saved['rh.cabnp_1060'] == saved['lh.cabnp_1070'] == 'NaN'
    with (output / 'roi_summary_diagnostics.csv').open(newline='') as stream:
        unsupported = next(row for row in csv.DictReader(stream) if row['roi_org'] == 'rh.cabnp_1060')
    assert unsupported['value_E'] == 'NaN' and unsupported['status'] == 'missing_atlas_support'
    with pytest.raises(FileExistsError):
        _volume.run_extraction(summary, query, output, atlas_path='atlas', key_path='key')


def test_mesh_change_during_read_is_rejected(atlas, deformation, tmp_path):
    path = tmp_path / 'changing.msh'
    path.write_text('original mesh')
    def loader(source):
        path.write_text('mesh changed while reading')
        return make_mesh([3.])
    with pytest.raises(ValueError, match='Native mesh changed during extraction'):
        extract_volume_values(path, '.', atlas, mesh_loader=loader,
                              coordinate_transform=lambda points, warp: points,
                              deformation_path=deformation)


def test_brain_tissue_prefilter_still_excludes_csf_and_surface_elements(atlas, deformation):
    mesh = make_mesh([4., 10000., 10000.], tags=[1, 3, 2])
    mesh.elm.elm_type[2] = 2
    values, audit, metadata = extract(mesh, atlas, deformation)
    assert values['lh.cabnp_1010'] == pytest.approx(4.)
    assert audit[0]['n_valid'] == 1
    assert metadata['n_brain_tetrahedra'] == 1


def test_independent_pilot_checks_include_wm_pallidum(atlas, deformation):
    from validate_native import independent_checks
    from _volume import _label_geometry
    labels = atlas.labels.assign(roi_name=['Cerebellum', 'Brainstem', 'Pallidum', 'Thalamus'])
    data = atlas.volume.copy()
    data[7, 1, 1] = 1060
    mapped_atlas = replace(atlas, labels=labels, volume=data)
    mesh = make_mesh([2., 4., 6., 8.], tags=[1, 2, 2, 1],
                     centers=[[3, 1, 1], [1, 1, 1], [5, 1, 1], [7, 1, 1]])
    raw, _, _ = extract(mesh, mapped_atlas, deformation)
    prepared, _, _ = _label_geometry(mesh, mapped_atlas, deformation, cache_dir=None,
                                     chunk_size=2, coordinate_transform=lambda points, warp: points)
    checks = independent_checks(mesh, mesh.elmdata[0].value, prepared, mapped_atlas, raw, deformation)
    assert len(checks) == 4
    assert all(row['absolute_difference'] <= 1e-12 for row in checks)
    pallidum = next(row for row in checks if row['roi_name'] == 'Pallidum')
    assert pallidum['n_valid'] == 1 and pallidum['extracted_mean'] == pytest.approx(8.)


def test_requested_statistics_share_native_load_and_match_hcp_selection(atlas, deformation):
    mesh = make_mesh([0., 10., 20., 100.], scales=np.cbrt([1000., 1., 3., 1000.]))
    reads = []
    def loader(path):
        reads.append(path)
        return deepcopy(mesh)
    statistics, audits, metadata = _volume.extract_volume_statistics(
        'synthetic.msh', '.', atlas, mesh_loader=loader, deformation_path=deformation,
        coordinate_transform=lambda points, warp: points,
        roi_methods=['mean', 'trimmean', 'percentile'])
    assert len(reads) == 1
    assert statistics['mean']['lh.cabnp_1010'] == pytest.approx(100070 / 2004)
    # Ordinary cutoffs are 1.5 and88; native-volume weights of the retained
    # values10 and20 are1 and3. Tail volumes do not control percentile selection.
    assert statistics['trimmean_5']['lh.cabnp_1010'] == pytest.approx(17.5)
    assert statistics['percentile_95']['lh.cabnp_1010'] == pytest.approx(88.)
    assert audits['trimmean_5'][0]['n_valid'] == 4
    assert audits['trimmean_5'][0]['n_retained'] == 2
    assert audits['trimmean_5'][0]['n_trimmed'] == 2
    assert audits['percentile_95'][0]['n_retained'] == 4
    assert audits['percentile_95'][0]['value_E'] == pytest.approx(88.)
    assert 'mean_E' not in audits['percentile_95'][0]
    assert metadata['n_brain_tetrahedra'] == 4


@pytest.mark.parametrize('values,trim_percent,expected,retained', [
    ([0., 1., 1., 1., 2.], 25, 1., 3),
    ([7.], 5, 7., 1),
    ([0., 100.], 5, np.nan, 0),
])
def test_trim_boundary_ties_singletons_and_empty_selection(atlas, deformation, values,
                                                          trim_percent, expected, retained):
    statistics, audits, _ = _volume.extract_volume_statistics(
        'synthetic.msh', '.', atlas, mesh_loader=lambda path: make_mesh(values),
        deformation_path=deformation, coordinate_transform=lambda points, warp: points,
        roi_methods=['trimmean'], trim_percent=trim_percent)
    identifier = f'trimmean_{trim_percent}'
    value = statistics[identifier]['lh.cabnp_1010']
    assert np.isnan(value) if np.isnan(expected) else value == pytest.approx(expected)
    diagnostic = audits[identifier][0]
    assert diagnostic['n_retained'] == retained
    assert diagnostic['n_valid'] == len(values)
    assert diagnostic['status'] == ('ok' if retained else 'empty_after_trimming')
    assert audits[identifier][1]['status'] == 'missing_atlas_support'


def test_percentile_retains_zero_signed_values_and_excludes_nonfinite_samples(atlas, deformation):
    mesh = make_mesh([-4., 0., np.nan, np.inf, np.nan],
                     centers=[[1, 1, 1]] * 4 + [[5, 1, 1]])
    statistics, audits, _ = _volume.extract_volume_statistics(
        'synthetic.msh', '.', atlas, mesh_loader=lambda path: deepcopy(mesh),
        deformation_path=deformation, coordinate_transform=lambda points, warp: points,
        roi_methods=['mean', 'percentile'])
    assert statistics['mean']['lh.cabnp_1010'] == pytest.approx(-2.)
    assert statistics['percentile_95']['lh.cabnp_1010'] == pytest.approx(-.2)
    first = audits['percentile_95'][0]
    assert first['negative_statistic'] and first['n_negative'] == 1
    assert first['n_valid'] == 2 and first['n_nonfinite'] == 2
    assert audits['percentile_95'][3]['status'] == 'no_finite_field'
    assert np.isnan(statistics['percentile_95']['lh.cabnp_1070'])


@pytest.mark.parametrize('methods', [('mean', 'trimmean', 'percentile'), ('trimmean', 'percentile')])
def test_multi_statistic_outputs_have_separate_descriptors_and_checksums(atlas, deformation, tmp_path,
                                                                       monkeypatch, methods):
    import json
    summary, query = tmp_path / 'summary.csv', tmp_path / 'query.csv'
    summary.write_text('simulation_id\na\n')
    query.write_text('full_file_path\nplaceholder\n')
    atlas_source, key_source = tmp_path / 'atlas.dlabel.nii', tmp_path / 'key.tsv'
    atlas_source.write_text('atlas')
    key_source.write_text('key')
    atlas = replace(atlas, provenance={
        'atlas_path': str(atlas_source), 'atlas_sha256': _volume.digest(atlas_source),
        'key_path': str(key_source), 'key_sha256': _volume.digest(key_source)})
    mesh_path = tmp_path / 'native.msh'
    mesh_path.touch()
    simulations = pd.DataFrame([
        {'simulation_id': identity, 'full_file_path': str(mesh_path), 'm2m_dir': str(tmp_path)}
        for identity in ['a', 'b']])
    monkeypatch.setitem(sys.modules, '_inputs', SimpleNamespace(resolve_simulations=lambda *args: simulations))
    monkeypatch.setattr(_volume, 'load_atlas', lambda *args: atlas)
    monkeypatch.setattr(_volume, '_default_deformation', lambda path: deformation)
    reads = []
    def loader(path):
        reads.append(path)
        return make_mesh([0., 10., 20., 100.], scales=np.cbrt([1000., 1., 3., 1000.]))
    output = _volume.run_extraction(
        summary, query, tmp_path / 'output', atlas_path='atlas', key_path='key',
        mesh_loader=loader, coordinate_transform=lambda points, warp: points, roi_methods=methods)
    assert len(reads) == 1
    assert (output / 'manifest.json').exists() == ('mean' in methods)
    expected = {'mean': 100070 / 2004, 'trimmean_5': 17.5, 'percentile_95': 88.}
    for method in methods:
        identifier = {'mean': 'mean', 'trimmean': 'trimmean_5', 'percentile': 'percentile_95'}[method]
        directory = output if method == 'mean' else output / 'statistics' / identifier
        qoi = pd.read_csv(directory / 'magnE_mean_all.csv')
        assert qoi.simulation_id.tolist() == ['a', 'b']
        assert qoi.roi_statistic.tolist() == [identifier, identifier]
        np.testing.assert_allclose(qoi['lh.cabnp_1010'], [expected[identifier]] * 2)
        manifest = json.loads((directory / 'manifest.json').read_text())
        assert manifest['status'] == 'complete' and manifest['roi_statistic'] == identifier
        assert manifest['n_simulations'] == 2 and manifest['n_unique_meshes'] == 1
        assert manifest['roi_statistic_metadata']['method'] == method
        assert manifest['roi_statistic_metadata']['quantile_method'] == 'linear'
        label_sidecar = pd.read_csv(directory / 'roi_labels.csv')
        assert label_sidecar.roi_statistic.eq(identifier).all()
        assert label_sidecar.weighting.eq(
            'ordinary_unweighted_percentile' if method == 'percentile' else 'native_tetrahedron_volume').all()
        for filename, checksum in manifest['output_sha256'].items():
            assert checksum == _volume.digest(directory / filename)
        diagnostics = pd.read_csv(directory / 'roi_summary_diagnostics.csv')
        assert len(diagnostics) == 8 and diagnostics.roi_statistic.eq(identifier).all()
        assert 'n_retained' in diagnostics


def test_geometry_fingerprint_uses_imported_implementation(atlas, deformation, monkeypatch):
    original = _volume.digest
    def fail_if_rehashing_loaded_source(path):
        if Path(path).resolve() == Path(_volume.__file__).resolve():
            raise AssertionError('Do not relabel loaded code by hashing later disk edits.')
        return original(path)
    monkeypatch.setattr(_volume, 'digest', fail_if_rehashing_loaded_source)
    _, _, metadata = extract(make_mesh([1.]), atlas, deformation)
    assert metadata['geometry']['implementation_sha256'] == _volume._IMPLEMENTATION_SHA256
