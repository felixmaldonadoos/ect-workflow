"""Multi-summary clinical saving and the single-job nine-master handoff."""

import csv
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import numpy as np
import pandas as pd
import pytest

from simnibs_parcel_analysis.hcp_clinical import build_clinical_tables
from test_hcp_clinical_table import course, simulation, stimulation


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def clinical_inputs(tmp_path, monkeypatch):
    specification = importlib.util.spec_from_file_location(
        'multi_summary_hcp_cli', ROOT / 'cli/postprocessing/hcp/prep_clinical_table.py',
    )
    cli = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(cli)
    labels = tmp_path / 'labels.csv'
    pd.DataFrame({'region': ['V1', 'V1'], 'LR': ['L', 'R'],
                  'regionLongName': ['Left V1', 'Right V1']}).to_csv(labels, index=False)
    source = tmp_path / 'extraction'
    source.mkdir()
    for statistic, value in [('mean', 2.), ('trimmean_5', 3.), ('percentile_95', 10.)]:
        folder = source if statistic == 'mean' else source / 'statistics' / statistic
        folder.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([
            simulation(value=value, roi_statistic=statistic),
            simulation('subj-cat-902-001', value=value, roi_statistic=statistic),
        ]).to_csv(folder / 'magnE_mean_all.csv', index=False)
        (folder / 'manifest.json').write_text(json.dumps({
            'roi_statistic_metadata': {'roi_statistic': statistic, 'quantile_method': 'linear'},
        }))
    reads = []

    def courses(path):
        reads.append('courses')
        return pd.DataFrame([course(), course('subj-cat-902'), course('subj-cat-999')])

    def sessions(path):
        reads.append('stimulus')
        return pd.DataFrame([stimulation(), stimulation('subj-cat-902', session_num=1)])

    monkeypatch.setattr(cli, 'load_course_data', courses)
    monkeypatch.setattr(cli, 'load_stimulation_data', sessions)
    arguments = ['--qoi-path', str(source / 'magnE_mean_all.csv'),
                 '--clinical-path', str(tmp_path / 'clinical.xlsx'),
                 '--region-labels', str(labels), '--output-dir', str(tmp_path / 'clinical'),
                 '--normalization-column', 'magnE_mean_brain_mean']
    return cli, arguments, tmp_path / 'clinical', reads


def test_clinical_cli_saves_all_methods_with_shared_cohort_and_normalization(clinical_inputs):
    cli, arguments, output, reads = clinical_inputs
    assert cli.main([*arguments, '--roi-methods', 'percentile', 'mean', 'trimmean']) == 0
    assert reads == ['courses', 'stimulus']
    for statistic, raw in [('mean', .5), ('trimmean_5', .75), ('percentile_95', 2.5)]:
        directory = output if statistic == 'mean' else output / 'statistics' / statistic
        master = pd.read_csv(directory / 'magnE_mean_clinical_master.csv')
        assert master.roi_statistic.tolist() == [statistic, statistic]
        assert master.person_id.tolist() == ['subj-cat-901', 'subj-cat-902']
        assert master['magnE_mean_lh.V1'].iloc[0] == raw
        assert master['magnE_mean_scaled_lh.V1'].iloc[0] == raw * 500
        assert np.isnan(master['magnE_mean_lh.V1'].iloc[1])
        assert master.magnE_mean_brain_mean.iloc[0] == 4
        assert set(pd.read_csv(directory / 'unassigned_clinical_series.csv').person_id) == {'subj-cat-999'}
        for filename in ['roi_labels.csv', 'match_summary.csv', 'manifest.json']:
            assert (directory / filename).is_file()
        manifest = json.loads((directory / 'manifest.json').read_text())
        assert manifest['roi_statistic'] == statistic
        assert manifest['roi_statistic_metadata']['quantile_method'] == 'linear'
        assert pd.read_csv(directory / 'match_summary.csv').roi_statistic.eq(statistic).all()
    original = (output / 'magnE_mean_clinical_master.csv').read_bytes()
    with pytest.raises(FileExistsError):
        cli.main([*arguments, '--roi-methods', 'mean', 'trimmean', 'percentile'])
    assert (output / 'magnE_mean_clinical_master.csv').read_bytes() == original


def test_clinical_cli_can_save_only_a_nonmean_method(clinical_inputs):
    cli, arguments, output, _ = clinical_inputs
    assert cli.main([*arguments, '--roi-methods', 'percentile']) == 0
    assert not (output / 'magnE_mean_clinical_master.csv').exists()
    assert (output / 'statistics/percentile_95/magnE_mean_clinical_master.csv').is_file()


def test_clinical_join_rejects_mixed_methods_and_retains_empty_roi_values():
    mixed = pd.DataFrame([simulation(roi_statistic='mean'),
                          simulation('subj-cat-902-001', roi_statistic='trimmean_5')])
    with pytest.raises(ValueError, match='roi_statistic|mixed'):
        build_clinical_tables(pd.DataFrame([course()]), pd.DataFrame([stimulation()]), mixed)
    tables = build_clinical_tables(
        pd.DataFrame([course()]), pd.DataFrame([stimulation()]),
        pd.DataFrame([simulation(roi_statistic='trimmean_5', **{'lh.V1': np.nan})]),
    )
    master = next(iter(tables.values()))
    assert master.roi_statistic.tolist() == ['trimmean_5']
    assert master['magnE_mean_lh.V1'].isna().all()
    assert master.simulation_match_status.tolist() == ['matched']


def test_all_master_job_writes_nine_separate_masters_with_one_hcp_extraction(tmp_path):
    query = tmp_path / 'shared query.csv'
    pd.DataFrame([
        {'step_result': 'mni_volumes', 'full_file_path': '/assets/tdcs_uq_gpc_MNI_magnE_mean.nii.gz'},
        {'step_result': 'fsavg_overlays', 'full_file_path': '/assets/tdcs_uq_gpc_fsavg.msh'},
    ]).to_csv(query, index=False)
    workbook = tmp_path / 'clinical.xlsx'
    workbook.write_text('stub clinical input')
    capture = tmp_path / 'calls.jsonl'
    interpreter = tmp_path / 'stub interpreter'
    interpreter.write_text(f'#!{sys.executable}\n' + textwrap.dedent(r'''
        import json, os, subprocess, sys
        from pathlib import Path
        arguments = sys.argv[1:]
        if arguments[:2] == ['-B', '-']:
            sys.exit(subprocess.run([sys.executable, *arguments], input=sys.stdin.read(), text=True).returncode)
        runner = Path(arguments[2])
        options = {}
        position = 3
        while position < len(arguments):
            option = arguments[position]
            position += 1
            if option == '--roi-methods':
                methods = []
                while position < len(arguments) and not arguments[position].startswith('--'):
                    methods.append(arguments[position]); position += 1
                options[option] = methods
            else:
                options[option] = arguments[position]; position += 1
        with Path(os.environ['SUMMARY_TEST_CAPTURE']).open('a') as stream:
            stream.write(json.dumps({'runner': str(runner), 'options': options}) + '\n')
        ids = ['mean', 'trimmean_5', 'percentile_95']
        if runner.name == 'extract_roi_values.py':
            assert options['--roi-level'] == 'both'
            output = Path(options['--results-root']) / 'hcp/hcp_fixture'
            output.mkdir(parents=True)
            Path(options['--result-path-file']).write_text(str(output) + '\n')
        else:
            output = Path(options['--output-dir'])
            cortex = options.get('--qoi-path', '').endswith('_cortex_all.csv')
            filename = 'magnE_mean_cortex_clinical_master.csv' if cortex else 'magnE_mean_clinical_master.csv'
            for identifier in ids:
                target = output if identifier == 'mean' else output / 'statistics' / identifier
                target.mkdir(parents=True)
                (target / filename).write_text('master fixture\n')
    ''').lstrip())
    interpreter.chmod(0o755)
    results = tmp_path / 'results root'
    environment = {**os.environ, 'ECT_WORKFLOW_ROOT': str(ROOT), 'QUERY_PATH': str(query),
                   'CLINICAL_PATH': str(workbook), 'RESULTS_ROOT': str(results),
                   'SIMNIBS_PYTHON': str(interpreter), 'SUBJECT_SCAN_MAP': '',
                   'ROI_METHODS': 'mean trimmean percentile', 'TRIM_PERCENT': '5', 'PERCENTILE': '95',
                   'SUMMARY_TEST_CAPTURE': str(capture), 'SLURM_JOB_ID': 'test_job'}
    completed = subprocess.run(['bash', str(ROOT / 'runners/postprocessing/make_clinical_master_all.sh')],
                               env=environment, capture_output=True, text=True, timeout=60)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    calls = [json.loads(line) for line in capture.read_text().splitlines()]
    assert len(calls) == 4
    assert sum(Path(call['runner']).name == 'extract_roi_values.py' for call in calls) == 1
    assert all(call['options']['--roi-methods'] == ['mean', 'trimmean', 'percentile'] for call in calls)
    assert len(list(results.rglob('*clinical_master.csv'))) == 9
    registry = next(results.glob('*/masters.tsv'))
    with registry.open(newline='') as stream:
        entries = list(csv.DictReader(stream, delimiter='\t'))
    assert len(entries) == 9
    assert {entry['roi_statistic'] for entry in entries} == {'mean', 'trimmean_5', 'percentile_95'}
